"""Figures of the paper (vector PDF).

Usage: python -m epmech.figs --data fig_data.pkl --claims results/claims.json --out figures [--only 1,2,...]

Input: fig_data.pkl (atomic_fig.pkl is read from the same directory) and the *_claims.json and CSV files next to claims.json.
Output: fig01.pdf to fig13.pdf in the --out directory.
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LogNorm, Normalize  # noqa: E402

from .moments import K_PER_MEV  # noqa: E402

B, O, G, R, P, S, K = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#333333"
MM = 1 / 25.4
SUB = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 7.5, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 6.8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7, "lines.linewidth": 1.3, "legend.frameon": False,
                     "pdf.fonttype": 42, "mathtext.fontset": "dejavusans", "figure.constrained_layout.use": True})
SER = {4: ("3d", O, "o"), 5: ("4d", B, "s"), 6: ("5d", R, "^")}


def fig(w=178, h=70, **k):
    return plt.subplots(figsize=(w * MM, h * MM), **k)


def tag(axs):
    for a, x in zip(np.ravel(axs), "abcdefgh"):
        a.set_title(f"({x})", loc="left", fontweight="bold")


def labels(a, x, y, size=5.4):
    """Element labels: for each point pick, from three rings of directions, the position with the least overlap with placed labels and all data points; draw a leader line when it is far from the point."""
    a.figure.canvas.draw()
    s = a.figure.dpi / 72
    P = a.transData.transform(np.c_[x, y])
    box = a.get_window_extent()
    dirs = [(np.cos(t), np.sin(t)) for t in np.pi / 4 * np.array([1, 3, 7, 5, 0, 4, 2, 6])]
    done = []
    for e, p in zip(x.index, P):
        w, h = 0.66 * size * len(e) * s, 1.0 * size * s
        best = None
        for j, ring in enumerate((2.6, 7, 12)):
            for i, (dx, dy) in enumerate(dirs):
                c = p + np.array([dx * (w / 2 + ring * s), dy * (h / 2 + ring * s)])
                if not (box.x0 < c[0] - w / 2 and c[0] + w / 2 < box.x1 and box.y0 < c[1] - h / 2 and c[1] + h / 2 < box.y1):
                    continue
                o = sum(max(0, (w + u) / 2 + 0.6 * s - abs(c[0] - q[0])) * max(0, (h + v) / 2 + 0.4 * s - abs(c[1] - q[1])) for q, u, v in done)
                o += sum(max(0, (w + 5 * s) / 2 - abs(c[0] - q[0])) * max(0, (h + 5 * s) / 2 - abs(c[1] - q[1])) for q in P) + (0.05 * i + 0.8 * j) * s
                if best is None or o < best[0]:
                    best = (o, c, j)
        done.append((best[1], w, h))
        a.annotate(e, (x[e], y[e]), xytext=(best[1] - p) / s, textcoords="offset points", ha="center", va="center", fontsize=size, color="#444444",
                   arrowprops=dict(arrowstyle="-", lw=0.35, color="#999999", shrinkA=0, shrinkB=1.5) if best[2] else None).set_in_layout(False)


def mechanism(d, c):
    """Three material variables: bond strength changes only the band width, filling moves the Fermi level, separation of the d levels deforms the common band; lower row: factors by which three quantities change in the first-principles results."""
    q, m = d["dos"], d["mat"].set_index(["cls", "lo"])
    e, n, z = (q[k].to_numpy() for k in ("energy", "N_0", "zd_0"))
    f, axs = fig(h=76, nrows=2, ncols=3, gridspec_kw={"height_ratios": (1.35, 1)})
    level = lambda zd, x: float(np.interp(x, zd, e))  # noqa: E731

    def band(a, x, y, xf, col, lab, alpha):
        k = x <= xf
        a.plot(x, y, color=col, label=lab)
        a.fill_between(np.r_[x[k], xf], np.r_[y[k], np.interp(xf, x, y)], color=col, alpha=alpha, lw=0)
        a.plot([xf, xf], [0, np.interp(xf, x, y)], color=col, lw=1.6)

    a, x0 = axs[0, 0], level(z, 5.5)
    band(a, e, n, x0, "#888888", "weak bonds", 0.25), band(a, 1.5 * e, n / 1.5, 1.5 * x0, B, "strong bonds", 0.25)
    a.set_title("(a) Bond strength", loc="left", fontweight="bold"), a.text(0.03, 0.8, "wider band,\nequal shape", transform=a.transAxes, va="top", fontsize=6.6, linespacing=1.3)
    a = axs[0, 1]
    a.plot(e, n, color=K), a.fill_between(e[z <= 4], n[z <= 4], color=K, alpha=0.18, lw=0)
    for x, col, lab, dx in ((4, R, "minimum:\nrigid lattice", -0.3), (5.5, B, "peak: strong\nscattering", 0.42)):
        u = level(z, x)
        a.plot([u, u], [0, 11.6], color=col, lw=1.3, ls="--"), a.text(u + dx, 12.1, lab, color=col, ha="center", va="bottom", fontsize=6.6, linespacing=1.2)
    a.set_title("(b) Band filling", loc="left", fontweight="bold")
    a = axs[0, 2]
    band(a, e, n, level(z, 5.5), B, "neighboring metals", 0.18), band(a, e, q["N_0.4"].to_numpy(), level(q["zd_0.4"].to_numpy(), 5.5), O, "distant metals", 0.35)
    a.set_title("(c) Chemical distance", loc="left", fontweight="bold"), a.text(0.03, 0.8, "deformed band,\nfewer states at $E_F$", transform=a.transAxes, va="top", fontsize=6.6, linespacing=1.3)
    for a in axs[0]:
        a.set(xlim=(-1, 1), ylim=(0, 16.5), xlabel="Energy (band widths)", yticks=[])
    axs[0, 0].set_ylabel("Density of states")
    for a in axs[0, [0, 2]]:
        a.legend(loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.2, fontsize=6.3, borderaxespad=0.1)
    near, low, far = m.loc[("bcc_near", 6.25)], m.loc[("bcc_near", 5.75)], m.loc[("bcc_far", 6.25)]
    s = c["shape"]["bercx"]["fit"]
    rows = ([1.5 ** s[k]["lS"][0] for k in ("eta", "K", "lam")], [near[k] / low[k] for k in ("en", "ph", "lam")], [far[k] / near[k] for k in ("en", "ph", "lam")])
    for a, v, t in zip(axs[1], rows, ("bond scale increased by half", "from 6 to 6.5 electrons per atom", "distant instead of neighboring metals")):
        a.barh((2, 1, 0), np.log2(v), color=(B, R, "#6A51A3"), height=0.62), a.axvline(0, color=K, lw=0.7)
        for y, w in zip((2, 1, 0), v):
            a.text(np.log2(w) + (0.07 if w >= 1 else -0.07), y, f"×{w:.1f}", va="center", ha="left" if w >= 1 else "right", fontsize=7.2)
        a.set(xlim=(-1.75, 2.2), ylim=(-0.5, 2.5), xticks=(-1, 0, 1, 2), xticklabels=("×0.5", "×1", "×2", "×4"), yticks=(2, 1, 0), yticklabels=("scattering", "stiffness", "coupling λ") if a is axs[1, 0] else ("", "", ""), xlabel="Change")
        a.set_title(t, fontsize=7)
    return f


def cases(d, c):
    f, ax = plt.subplots(2, 4, figsize=(178 * MM, 104 * MM))
    pal = [B, R, G, P]
    for a, s in zip(ax.ravel(), d["cases"]):
        w = s["w"]
        if "parts" in s:
            z = sorted(s["parts"], key=lambda e: -s["lam_k"][e])
            a.stackplot(w, [s["parts"][e] for e in z], colors=pal[: len(z)], alpha=0.55, lw=0, labels=z)
            a.legend(loc="upper right", handlelength=1, columnspacing=.8, handletextpad=.4, ncol=3 if len(z) > 2 else 1)
        else:
            a.fill_between(w, s["a"], color="#999999", alpha=0.5, lw=0, label="not divided")
            a.legend(loc="upper right", handlelength=1)
        a.plot(w, s["a"], color=K, lw=0.6)
        a.set_ylim(0, 1.32 * s["a"].max()), a.set_xlim(0, w[s["a"] > 1e-3 * s["a"].max()].max() * 1.03)
        b = a.twinx()
        cum = np.r_[0, np.cumsum(0.5 * ((s["a"] / w)[1:] + (s["a"] / w)[:-1]) * np.diff(w)) * 2]
        b.plot(w, cum / cum[-1], color=K, lw=0.9, ls="--")
        b.set_ylim(0, 1.32), b.set_yticks([0, 0.5, 1], ["0", "0.5", "1"] if a in (ax[0, 3], ax[1, 3]) else [""] * 3)
        b.tick_params(axis="y", length=2)
        if a in (ax[0, 3], ax[1, 3]):
            b.set_ylabel("Cumulative λ", rotation=270, labelpad=11, fontsize=7)
        a.set_title(f"{s['formula'].translate(SUB) if s['formula'] != 'HPd' else 'PdH'}:  λ = {s['lam']:.2f},  $T_c$ = {s['tc']:.0f} K", fontsize=7)
        a.set_xlabel("ω (meV)")
    ax[0, 0].set_ylabel(r"$\alpha^2F$"), ax[1, 0].set_ylabel(r"$\alpha^2F$")
    return f


def experiment(d, c):
    """Calculated and measured T_c: materials accounted for by the phonon mechanism, and the deviation of the narrow-band 3d metals."""
    m = d["at"]["exp_mu"]
    f, ax = fig(h=84, ncols=2)
    a = ax[0]
    col = {"sp": (G, "o"), "4d/5d and early 3d": (B, "s"), "3d (V–Ni)": (R, "^")}
    lo = 0.013  # calculated values below 0.01 K sit on the lower frame, marked by downward arrows
    x = np.geomspace(0.05, 40, 5)
    a.fill_between(x, x / 2, x * 2, color="#EEEEEE", lw=0), a.plot(x, x, color=K, lw=0.7)
    for k, (cc, mk) in col.items():
        g = m[(m.cls == k) & (m.tc_all > 0)]
        a.scatter(g.tx, g.tc_all, s=15, marker=mk, color=cc, alpha=0.8, lw=0, label={"sp": "sp metals", "3d (V–Ni)": "narrow 3d bands (V–Ni)"}.get(k, "4d, 5d and early 3d metals"))
    lab = {"V": (-9, -2), "Nb3Sn": (-10, 6), "Pb": (4, -7), "Al": (4, -4), "Ti": (-9, 3), "Zr": (4, 1), "NbS2": (-26, 0), "Hf": (4, 1), "V3Pd": (5, -2), "Ir": (4, -5), "TaB": (4, -2), "Nb5Sb4": (-28, 2), "CaPb": (4, 0)}
    for r in m[m.tc_all > 0].itertuples():
        if r.formula in lab:
            a.annotate(r.formula.translate(SUB), (r.tx, r.tc_all), xytext=lab[r.formula], textcoords="offset points", fontsize=6)
    for r in m[m.tc_all == 0].itertuples():
        a.annotate("", (r.tx, 0.0102), xytext=(r.tx, 0.02), arrowprops=dict(arrowstyle="-|>", color=col[r.cls][0], lw=1)), a.text(r.tx * 0.92, lo, r.formula, fontsize=6, ha="right", va="center")
    a.set(xscale="log", yscale="log", xlim=(0.05, 40), ylim=(0.01, 400), xlabel=r"Measured $T_c$ (K)", ylabel=r"Calculated $T_c$ (K)")
    for x in (a.xaxis, a.yaxis):
        x.set_major_formatter("{x:g}")
    a.legend(loc="upper left", handletextpad=0.1, borderaxespad=0.1)
    rng, a = np.random.default_rng(1), ax[1]
    for i, (k, (cc, mk)) in enumerate(col.items()):
        g = m[(m.cls == k) & (m.mu_ad >= 0)]
        w = c["exp2_" + k]
        assert len(g) == w["n_fit"]  # the points are the same materials as the counts and medians
        a.scatter(i + rng.uniform(-0.16, 0.16, len(g)), g.mu_ad, s=13, marker=mk, color=cc, alpha=0.65, lw=0)
        a.plot([i - 0.28, i + 0.28], [w["mu_ad"][0]] * 2, color=K, lw=1.6), a.vlines(i + 0.33, w["mu_ad"][1], w["mu_ad"][2], color=K, lw=0.9)
    a.axhspan(0.1, 0.13, color="#DDDDDD", lw=0, zorder=0), a.text(-0.45, 0.135, "usual range", fontsize=6.3, color="#666666")
    a.annotate("additional reduction of $T_c$:\nspin fluctuations", (1.95, 0.37), xytext=(0.75, 0.43), fontsize=6.5, ha="center", linespacing=1.3, arrowprops=dict(arrowstyle="-", color=K, lw=0.6))
    a.set_xticks(range(3), ["sp metals", "4d, 5d and\nearly 3d", "narrow 3d\n(V–Ni)"]), a.set(ylabel=r"Effective repulsion $\mu^*_{\mathrm{AD}}$", ylim=(0, 0.48), xlim=(-0.5, 2.6))
    tag(ax)
    return f


def logfit(a, x, y, **k):
    p = np.polyfit(np.log(x), np.log(y), 1)
    t = np.array([min(x), max(x)])
    a.plot(t, np.exp(np.polyval(p, np.log(t))), **k)


LAB_SHAPE = {"Nb": (4, 3), "V3Si": (4, 3), "Nb3Sn": (4, 3), "Mo": (4, -8), "Pt": (4, -8), "NbRu3C": (4, 3), "TaRu3C": (4, -8), "Mo3Pt": (4, 3)}
MAP = {("Nb", 229): ("Nb", (5, 2), 0), ("Pb", 225): ("Pb", (5, 2), 0), ("Al", 225): ("Al", (5, -3), 0), ("V", 229): ("V", (5, 2), 0), ("V3Si", 223): ("V₃Si", (5, 2), 0), ("Nb3Sn", 223): ("Nb₃Sn", (5, 2), 0), ("NbC", 225): ("NbC", (5, 2), 0), ("MgB2", 191): ("MgB₂", (5, 2), 0),
       ("HPd", 225): ("PdH", (5, 2), 0), ("Mo", 229): ("Mo", (5, -3), 0), ("W", 229): ("W", (5, -3), 0), ("Re", 194): ("Re", (5, 2), 0), ("KB6", 221): ("KB₆", (5, 2), 0),
       ("NbRu3C", 221): ("NbRu₃C", (-37, 1), 1), ("Zr3Sn", 223): ("Zr₃Sn", (-33, -7), 1), ("RhS2", 205): ("RhS₂", (6, 1), 1), ("IrS2", 205): ("IrS₂", (6, -8), 1), ("Ta(BMo)2", 127): ("TaMo₂B₂", (6, -3), 1),
       ("Re2W", 194): ("Re₂W", (-32, 3), 1), ("NbRh", 10): ("NbRh", (-12, 7), 1), ("Mo3Pt", 223): ("Mo₃Pt", (3, -11), 1), ("TaRu3C", 221): ("TaRu₃C", (-38, -7), 1), ("ScO", 225): ("ScO", (5, 2), 1)}


def transfer(d, c):
    """Properties carried from the elements into compounds: scattering strength and stiffness carry over, the coupling constant does not."""
    f, ax = fig(h=68, ncols=3)
    u = d["u"].set_index("entry").formula
    show = {"NbC": (5, -8), "MgB2": (5, -8), "Al": (5, -8), "Pb": (5, -3), "NbN": (5, -8), "K": (5, -3)}
    for a, k, lab, col, lim, tk, h in ((ax[0], "W", r"$\lambda\langle\omega^2\rangle$ (meV$^2$)", B, (3, 6e3), None, "Pairing strength:\ninherited from the elements"), (ax[1], "K", r"$\langle\omega^2\rangle$ (meV$^2$)", G, (15, 2.5e4), None, "Lattice stiffness:\ninherited from the elements"),
                                       (ax[2], "lam", "λ", R, (0.05, 4), [0.1, 0.3, 1, 3], "Coupling constant:\nproperty of the compound")):
        y, p = d["at"]["add_" + k]
        a.scatter(p, y, s=4, lw=0, color=col, alpha=0.45, rasterized=True)
        a.plot(lim, lim, color=K, lw=0.8, ls="--")
        a.text(0.97, 0.04, f"r = {c['add_' + k]['r'][0]:.2f}", transform=a.transAxes, ha="right", fontsize=7.5)
        a.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="Expected from elements: " + lab, ylabel="First principles: " + lab, box_aspect=1)
        a.text(0.5, 1.03, h, transform=a.transAxes, ha="center", va="bottom", fontsize=7, linespacing=1.3)
        if tk:
            a.minorticks_off(), a.set_xticks(tk, [f"{v:g}" for v in tk]), a.set_yticks(tk, [f"{v:g}" for v in tk])
    tag(ax)
    return f


def periodic(d, c):
    from pymatgen.core import Element

    e = d["at"]["el"]
    f, axs = plt.subplots(2, 2, figsize=(178 * MM, 118 * MM))
    for a, (k, lab, cm, nm, tk, ft) in zip(axs.ravel(), (("eta", r"$\eta_\kappa/x_\kappa$ (eV Å$^{-2}$)", plt.cm.Blues, LogNorm(0.25, 8), [0.3, 0.5, 1, 2, 5], ".1f"), ("Phi", r"$\Phi_\kappa$ (eV Å$^{-2}$)", plt.cm.Oranges, LogNorm(0.8, 20), [1, 2, 5, 10, 20], ".1f"), ("lam", r"$\lambda_\kappa/x_\kappa$", plt.cm.Purples, LogNorm(0.02, 0.85), [0.03, 0.1, 0.3, 0.6], ".2f"), ("tcmax", r"$T_c^{\max}$ (K)", plt.cm.Greens, LogNorm(6, 150), [10, 20, 50, 100], ".0f"))):
        for z in range(1, 84):
            el = Element.from_Z(z)
            if 57 < z < 71 or el.group == 18:
                continue
            r, g = el.row, 3 if z in (57, 71) else el.group
            if z in (57, 71):  # group 3, period 6: La in the upper half of the cell, Lu in the lower
                v = e[k][el.symbol]
                y0 = -r + (0.48 if z == 57 else 0)
                a.add_patch(plt.Rectangle((g, y0), 0.94, 0.46, fc=cm(nm(v)), ec="white"))
                w_ = "white" if nm(v) > 0.72 else K
                a.text(g + 0.06, y0 + 0.22, el.symbol, ha="left", va="center", fontsize=3.4, fontweight="bold", color=w_), a.text(g + 0.9, y0 + 0.22, format(v, ft), ha="right", va="center", fontsize=3.2, color=w_)
                continue
            on = el.symbol in e.index
            v = e[k][el.symbol] if on else None
            a.add_patch(plt.Rectangle((g, -r), 0.94, 0.94, fc=cm(nm(v)) if on else "#EEEEEE", ec="white"))
            tc = "white" if on and nm(v) > 0.72 else K
            a.text(g + 0.47, -r + 0.63, el.symbol, ha="center", va="center", fontsize=5.6, fontweight="bold", color=tc)
            if on:
                a.text(g + 0.47, -r + 0.25, format(v, ft), ha="center", va="center", fontsize=4.2, color=tc)
        a.set_xlim(0.9, 18.1), a.set_ylim(-6.1, 0.1), a.set_aspect("equal"), a.axis("off")
        a.set_title({"eta": "Scattering strength", "Phi": "Stiffness of the bonds", "lam": "Coupling constant", "tcmax": "Temperature scale"}[k], fontsize=7.5)
        cb = f.colorbar(mpl.cm.ScalarMappable(nm, cm), ax=a, label=lab, orientation="horizontal", shrink=0.7, pad=0.01, aspect=30, ticks=tk, format="%g")
        cb.ax.minorticks_off()
    tag(axs)
    return f


def scale(d, c):
    """d bond scale: peak near half filling; scattering and stiffness grow together with it and their ratio is nearly constant; at fixed band shape λ does not increase with bond strength."""
    from .atomic import group, row

    e = d["at"]["el"]
    e = e[e.S.notna()].copy()
    e["g"], e["r"] = [group(x) for x in e.index], [row(x) for x in e.index]
    e = e.sort_values(["r", "g"])
    f, axs = fig(h=128, nrows=2, ncols=3)
    ax, v = axs.ravel(), d["at"]["inv"].loc[e.index]
    a = ax[0]
    for r, (n, col, m) in SER.items():
        q = e[(e.r == r) & (e.index != "La")]
        a.plot(q.g, q.S, m + "-", ms=4, color=col, label=n)
        for x in ("Nb", "Re", "Cr", "Ag"):
            if x in q.index:
                a.annotate(x, (q.g[x], q.S[x]), xytext={"Ag": (0, -9), "Nb": (-22, 22), "Cr": (0, -10)}.get(x, (0, 5)), textcoords="offset points", ha="center", fontsize=6.5, arrowprops=dict(arrowstyle="-", lw=.5, color=K, shrinkA=0, shrinkB=2) if x == "Nb" else None)
    a.axvspan(5.5, 8.5, color=O, alpha=0.13, lw=0), a.text(7, 0.05, "strongest bonds:\nhalf-filled d band", ha="center", fontsize=6.5, linespacing=1.3)
    a.set(xlabel="Group", ylabel=r"Bond scale $W_d/d^2$ (eV Å$^{-2}$)", xticks=range(3, 12), ylim=(0, 1.5))
    a.legend(loc="upper right", handlelength=1.2, borderaxespad=0.1)
    for a, y, lab, yl, yt, s in ((ax[1], e.eta, "Scattering strength η (eV Å$^{-2}$)", (0.9, 11), [1, 2, 5, 10], c["S_eta"]["slope"]), (ax[2], e.Phi, "Lattice stiffness Φ (eV Å$^{-2}$)", (3.5, 24), [5, 10, 20], c["S_Phi"]["slope"]), (ax[4], v.eta, "η from total spectra (eV Å$^{-2}$)", (0.35, 16), [0.5, 1, 2, 5, 10], c["inv_S"]["slope"])):
        for r, (n, col, m) in SER.items():
            i = e.index[e.r == r]
            if a is ax[4]:
                a.errorbar(e.S[i], y[i], [y[i] - v.lo[i], v.hi[i] - y[i]], fmt=m, ms=3.5, lw=0.7, color=col)
            else:
                a.scatter(e.S[i], y[i], s=15, color=col, marker=m, lw=0)
        logfit(a, e.S, y, color=K, lw=0.9, ls="--")
        a.text(0.04, 0.96, f"exponent {s[0]:.2f}", transform=a.transAxes, va="top", fontsize=6.8)
        a.set(xscale="log", yscale="log", xlabel=r"Bond scale $W_d/d^2$ (eV Å$^{-2}$)", ylabel=lab, ylim=yl, xlim=(0.38, 1.5))
        a.minorticks_off(), a.set_xticks([0.4, 0.6, 0.8, 1, 1.4], ["0.4", "0.6", "0.8", "1", "1.4"]), a.set_yticks(yt, [f"{w:g}" for w in yt])
    a = ax[3]
    for r, (n, col, m) in SER.items():
        q = e[(e.r == r) & (e.index != "La")]
        a.plot(q.g, q.ratio, m + "-", ms=4, color=col)
    a.text(7, 0.05, "bond scale cancels:\nratio within a factor of two", ha="center", fontsize=6.5, linespacing=1.3)
    a.set(xlabel="Group", ylabel="η/Φ", xticks=range(3, 12), ylim=(0, 0.55))
    a, x, h = ax[5], c["expo"], c["shape"]
    w3 = lambda q, k: [q[z]["lS"] for z in k]  # noqa: E731
    for i, (v3, lab, col, m) in enumerate((([x["base"][z] for z in ("eta", "Phi", "lam")], "equal electron count", "#888888", "o"), ([x["dg2"][z] for z in ("eta", "Phi", "lam")], "neighboring groups", G, "s"),
                                          (w3(h["bercx"]["fit"], ("eta", "K", "lam")), "equal band shape, Bercx", B, "^"), (w3(h["bete"]["fit"], ("eta", "Phi", "lam")), "equal band shape, BETE-NET", R, "D"))):
        w = np.array(v3)
        a.errorbar(np.arange(3) + 0.17 * (i - 1.5), w[:, 0], [w[:, 0] - w[:, 1], w[:, 2] - w[:, 0]], fmt=m, ms=3.6, lw=1, capsize=2, color=col, label=lab)
    a.axhline(0, color=K, lw=0.6), a.plot([-0.45, 1.45], [1, 1], color=K, lw=0.8, ls="--")
    a.text(2, -1.3, "no gain", ha="center", fontsize=6.5)
    a.set_xticks(range(3), ["η", "Φ", "λ"]), a.set(ylabel="Exponent of the bond scale", ylim=(-1.5, 4.3), xlim=(-0.5, 2.5))
    a.legend(loc="upper right", fontsize=6, borderaxespad=0.1)
    tag(axs)
    for a, y in ((ax[1], e.eta), (ax[2], e.Phi), (ax[4], v.eta)):  # place labels after the layout is final
        labels(a, e.S, y, 5)
    return f


def shape(d, c):
    """Effect of the band shape on superconductivity: charge transfer moves the Fermi level off the band peak; λ increases with the band shape; at equal band shape stronger bonds do not increase λ."""
    h, q = d["at"]["shape"], c["shape"]
    f, axs = fig(h=128, nrows=2, ncols=2)
    ax = axs.ravel()
    st = (("bercx", B, "^", "Bercx et al.", -0.12), ("bete", R, "D", "BETE-NET", 0.12))
    a = ax[0]
    for nm, col, m, lab, o in st:
        z = h[nm]
        g = z.H.groupby(np.minimum(z.dg, 7))
        t = np.exp(g.quantile([0.25, 0.5, 0.75]).unstack())[g.size() >= 5]
        a.errorbar(t.index + o, t[0.5], [t[0.5] - t[0.25], t[0.75] - t[0.5]], fmt=m, ms=3.6, lw=0.9, capsize=2, color=col, label=lab)
    a.set(xlabel="Distance of the metals in the series (groups)", ylabel=r"Band shape $N(E_F)\,W_d$", ylim=(0, 7.4), xticks=range(8))
    a.set_xticklabels([*map(str, range(7)), "≥7"])
    a.text(0.9, 6.55, "similar metals:\ncommon d band", fontsize=6.5, va="center", linespacing=1.3), a.text(7.3, 5.2, "distant metals:\nFermi level off the peak", fontsize=6.5, ha="right", va="center", linespacing=1.3)
    a.legend(loc="upper right", handletextpad=0.2, borderaxespad=0.1)
    a = ax[1]
    for nm, col, m, lab, o in st:
        z = h[nm]
        a.scatter(np.exp(z.H), z.lam, s=9, lw=0, marker=m, color=col, alpha=0.5)
    z = pd.concat([h["bercx"], h["bete"]]).drop_duplicates("formula").set_index("formula")
    for x, o in LAB_SHAPE.items():
        if x in z.index:
            a.plot(np.exp(z.H[x]), z.lam[x], "o", ms=5, mfc="none", color=K, mew=0.8), a.annotate(x.translate(SUB), (np.exp(z.H[x]), z.lam[x]), xytext=o, textcoords="offset points", fontsize=6.3)
    a.set(xscale="log", yscale="log", xlabel=r"Band shape $N(E_F)\,W_d$", ylabel="λ", xlim=(0.4, 9), ylim=(0.06, 4))
    a.minorticks_off(), a.set_xticks([0.5, 1, 2, 5], ["0.5", "1", "2", "5"]), a.set_yticks([0.1, 0.2, 0.5, 1, 2], ["0.1", "0.2", "0.5", "1", "2"])
    a.text(0.04, 0.96, "Fermi level in a band peak:\nstrong coupling", transform=a.transAxes, va="top", fontsize=6.5, linespacing=1.3)
    for a, k, lab, yl, yt, note in ((ax[2], "eta", r"η at equal band shape (eV Å$^{-2}$)", (0.5, 14), [1, 2, 5, 10], "stronger bonds:\nstronger scattering"), (ax[3], "lam", "λ at equal band shape", (0.06, 4), [0.1, 0.2, 0.5, 1, 2], "stronger bonds:\nno gain in coupling")):
        for nm, col, m, lb, o in st:
            z, w = h[nm], q[nm]["fit"][k]
            y = np.log(z["MW" if (nm, k) == ("bercx", "eta") else k]) - w["H"][0] * (z.H - np.log(2.0))
            a.scatter(np.exp(z.lS), np.exp(y), s=9, lw=0, marker=m, color=col, alpha=0.5)
            x, s = np.array([z.lS.min(), z.lS.max()]), w["lS"]
            a.plot(np.exp(x), np.exp(y.mean() + s[0] * (x - z.lS.mean())), color=col, lw=1.4, label=f"exponent {s[0]:.2f} [{s[1]:.2f}, {s[2]:.2f}]".replace("-", "−"))
        a.set(xscale="log", yscale="log", xlabel=r"Bond scale $W_d/d^2$ (eV Å$^{-2}$)", ylabel=lab, ylim=yl, xlim=(0.38, 1.45))
        a.minorticks_off(), a.set_xticks([0.4, 0.6, 0.8, 1, 1.4], ["0.4", "0.6", "0.8", "1", "1.4"]), a.set_yticks(yt, [f"{u:g}" for u in yt])
        a.text(0.04, 0.96, note, transform=a.transAxes, va="top", fontsize=6.8, linespacing=1.3), a.legend(loc="lower right" if k == "eta" else "upper right", fontsize=6.3)
    tag(ax)
    return f


def tightbinding(d, c):
    """d band filling: with the Fermi level in a peak scattering is strong and the lattice soft; in a valley scattering is weak and the lattice stiff."""
    t = d["at"]["tb"]
    f, axs = fig(h=132, nrows=2, ncols=2)
    ax = axs.ravel()[[0, 1, 3, 2]]
    o = t["bcc", "mid"]
    z = o["zd"]
    k = (z > 0.6) & (z < 9.4)
    for y, col, lab in ((o["rep"] + o["first"], "#888888", "rigidity of the bonds"), (o["second"], P, "electronic screening"), (o["Phi"], R, "restoring force Φ")):
        ax[0].plot(z[k], y[k], color=col, label=lab)
    ax[0].axhline(0, color=K, lw=0.6)
    ax[0].set(ylabel=r"Force constant (units of $W_d/d^2$)", ylim=(-32, 62))
    ax[0].legend(loc="upper right"), ax[0].text(0.7, -30, "bcc", fontsize=7)
    a = ax[1]
    a.axvspan(3.3, 4.7, color="#DDDDDD", alpha=0.6, lw=0)
    for s, ls in (("bcc", "-"), ("fcc", "--")):
        o = t[s, "mid"]
        z = o["zd"]
        k = (z > 0.6) & (z < 9.4)
        a.plot(z[k], o["eta"][k], color=B, ls=ls, label=f"scattering η, {s}"), a.plot(z[k], o["Phi"][k], color=R, ls=ls, label=f"restoring force Φ, {s}")
    a.axhline(0, color=K, lw=0.6)
    a.text(4, 19.3, "bcc minimum:\nrigid, weak coupling\n(Cr, Mo, W)", ha="center", va="bottom", fontsize=6.5, linespacing=1.3)
    a.annotate("peaks: strong scattering,\nsoft lattice", (6.3, 8.1), xytext=(7.3, 14.5), fontsize=6.2, ha="center", linespacing=1.3, arrowprops=dict(arrowstyle="-", color=K, lw=0.6))
    a.annotate("", (2.0, 7.4), xytext=(6.4, 14.2), arrowprops=dict(arrowstyle="-", color=K, lw=0.6, alpha=0.6))
    a.set(ylabel=r"η, Φ (units of $W_d/d^2$)", ylim=(-1, 37))
    a.legend(ncol=2, loc="upper center", columnspacing=0.8, handlelength=1.4, fontsize=6)
    a = ax[3]
    for s, col, ls in (("bcc", K, "-"), ("fcc", G, "--")):
        o = t[s, "mid"]
        z = o["zd"]
        k = (z > 0.6) & (z < 9.4)
        a.plot(o["eta"][k], o["Phi"][k], color=col, ls=ls, label=s)
        if s == "bcc":
            for n in (2, 4, 6, 8):
                x, y = np.interp(n, z, o["eta"]), np.interp(n, z, o["Phi"])
                a.plot(x, y, "o", ms=3.4, color=col), a.annotate(str(n), (x, y), xytext=(5, 2), textcoords="offset points", fontsize=6.8)
    a.text(0.97, 0.96, "strong scattering goes\nwith a weak restoring force", transform=a.transAxes, ha="right", va="top", fontsize=6.5, linespacing=1.3)
    a.set(xlabel=r"Scattering η (units of $W_d/d^2$)", ylabel=r"Restoring force Φ (units of $W_d/d^2$)", xlim=(0, 9.5), ylim=(0, 21)), a.legend(loc="lower left")
    b = d["bin"]
    for k, col, ls in (("0", B, "-"), ("0.2", "#5B9BC8", "--"), ("0.4", "#A9CBE3", "-")):
        q = b[(b.d_electrons > 1) & (b.d_electrons < 9)]
        ax[2].plot(q.d_electrons, q["eta_" + k], color=col, ls=ls, label=rf"Δ = {k} $W_d$" if k != "0" else "Δ = 0 (common band)")
    ax[2].annotate("second maximum\nsuppressed", (5.5, 3.9), xytext=(5.3, 9.1), fontsize=6.3, ha="center", va="bottom", linespacing=1.3, arrowprops=dict(arrowstyle="-|>", color=K, lw=0.7))
    ax[2].set(ylabel=r"Scattering η (units of $W_d/d^2$)", ylim=(0, 14.5)), ax[2].legend(loc="upper right", fontsize=6.3)
    for a in ax[:3]:
        a.set_xlabel("d electrons per atom"), a.set_xticks(range(1, 10))
    tag(axs)
    return f


def relation(d, c):
    """Restoring force against scattering strength (both in units of the bond scale): binned medians of the structure classes and a common straight line."""
    q = c["rel"]
    b, g = q["all"]["b"][0], q["all"]["g"][0]
    f, ax = fig(h=62, ncols=3)
    x = np.linspace(0.8, 9.6, 100)
    for k, col, m, lab, dx in (("bcc", B, "o", "bcc-derived", -.07), ("cp", R, "s", "close-packed", 0), ("other", "#888888", "^", "other (A15, σ, …)", .07)):
        z = np.array(q["bins"][k])
        for a, i in ((ax[0], 1), (ax[1], 4)):
            a.errorbar(z[:, 0] + dx, z[:, i], np.abs(z[:, [i + 1, i + 2]].T - z[:, i]), fmt=m, color=col, ms=4, lw=.8, label=lab)
    ax[0].plot(x, b - g * x, color=K, lw=1.1), ax[1].plot(x, c["AB_q"][2] * x / (b - g * x), color=K, lw=1.1)
    ax[0].set(ylabel=r"Φ (units of $W_d/d^2$)", ylim=(0, 17)), ax[1].set(ylabel="λ", ylim=(0, 1.7))
    for a in ax[:2]:
        a.set(xlabel=r"η (units of $W_d/d^2$)", xlim=(0.5, 10))
    p, s = np.array(q["same"]["points"]), q["same"]["all"]["slope"][0]
    ax[2].plot(*p.T, "o", ms=1.8, color=B, alpha=.45, mew=0, rasterized=True), ax[2].plot([-4, 4], [-4 * s, 4 * s], color=K, lw=1.1)
    ax[2].set(xlabel=r"Δη (units of $W_d/d^2$)", ylabel=r"ΔΦ (units of $W_d/d^2$)", xlim=(-2, 2), ylim=(-2.2, 2.2))
    ax[0].legend(loc="lower left"), ax[0].text(9.7, 16.2, "stronger scattering,\nsofter lattice", ha="right", va="top", fontsize=6.5, linespacing=1.3)
    ax[1].text(0.9, 1.62, "coupling rises faster\nthan the scattering", va="top", fontsize=6.5, linespacing=1.3), ax[2].text(1.9, 2.1, "same composition,\ndifferent structure", ha="right", va="top", fontsize=6.5, linespacing=1.3)
    tag(ax)
    return f


def discovery(d, c):
    """Schematic of the stepwise search and test of the two-stage criterion on independent compounds."""
    f = plt.figure(figsize=(178 * MM, 112 * MM))
    s = f.add_gridspec(2, 2, height_ratios=(1, 1.25))
    a, ax = f.add_subplot(s[0, :]), [f.add_subplot(s[1, i]) for i in (0, 1)]
    T = (("Composition", "bond strength, mass,\ntemperature scale"), ("Electron count,\nstructure", "band filling,\nelectronic screening"), ("Electronic\nstructure", "band shape $N(E_F)W_d$,\npeak or minimum"),
         ("Lattice\ndynamics", "soft modes,\nstability, $T_c$"), ("Synthesis,\nmeasurement", "λ, $T_c$, phonons,\nspecific heat"))
    a.set(xlim=(0, 10), ylim=(0, 3)), a.axis("off")
    for i, (h, u) in enumerate(T):
        x = 2 * i + .06
        a.add_patch(mpl.patches.FancyBboxPatch((x, 1.05), 1.72, 1.6, boxstyle="round,pad=0,rounding_size=0.08", fc=("#E8F1F8", "#E8F1F8", "#E8F1F8", "#FBEFE6", "#EAF5F0")[i], ec=(B, B, B, R, G)[i], lw=1.3 if i in (0, 2) else .8, ls="-" if i in (0, 2) else "--"))
        a.text(x + .86, 2.2, h, ha="center", va="center", fontsize=7, fontweight="bold"), a.text(x + .86, 1.45, u, ha="center", va="center", fontsize=6.4, linespacing=1.4)
        if i < 4:
            a.annotate("", (x + 1.98, 1.85), (x + 1.74, 1.85), arrowprops=dict(arrowstyle="-|>", color=K, lw=.9))
    a.plot([8.92, 8.92, .92], [1.05, .45, .45], color=G, lw=.9), a.annotate("", (.92, 1.03), (.92, .44), arrowprops=dict(arrowstyle="-|>", color=G, lw=.9))
    a.text(4.92, .2, "refined elemental properties and classes of materials", ha="center", va="center", fontsize=7, color=G)
    for q, z, col, xl, yl in ((ax[0], c["screen"]["quint"], B, "Temperature scale expected from the elements (K)", r"Fraction with $T_c\geq10$ K"), (ax[1], c["band"]["quint"], R, r"Band shape $N(E_F)W_d$", r"Fraction with $T_c\geq5$ K")):
        z = np.array(z)
        q.errorbar(z[:, 0], z[:, 1], np.clip([z[:, 1] - z[:, 2], z[:, 3] - z[:, 1]], 0, None), fmt="o-", color=col, ms=4.5, lw=1)
        q.set(xlabel=xl, ylabel=yl), q.set_ylim(-.004 if q is ax[0] else -.02, None)
        w = c["screen"]["cut"] if q is ax[0] else (z[3, 0] + z[4, 0]) / 2
        lim = q.get_xlim()
        q.axvspan(lim[0], w, color="#DDDDDD", alpha=.45, lw=0), q.axvline(w, color=K, lw=.8, ls="--"), q.set_xlim(lim)
        q.text(.03, .95, "excluded by\ncomposition alone" if q is ax[0] else "Fermi level\noff the peak", transform=q.transAxes, va="top", fontsize=6.5, linespacing=1.3)
    tag([a, *ax])
    return f


def lattice(d, c):
    """Matthias rule: bcc phases with a common d band have two peaks, and the second is suppressed when the metals are distant; close-packed phases peak near seven electrons."""
    t = d["mat"]
    f, ax = fig(h=80, ncols=3)
    for l, col, m, ls, lab in (("bcc_near", B, "o", "-", "bcc-derived, neighboring groups"), ("bcc_far", "#7FB4D8", "o", "--", "bcc-derived, distant groups"), ("cp_near", R, "s", "-", "close-packed, neighboring groups"), ("other_near", "#888888", "^", ":", "A15, σ and others, neighboring groups")):
        q = t[t.cls == l]
        for a, k in zip(ax, ("en", "lam", "f5")):
            for i, v in enumerate(q.iloc[u] for u in np.split(np.arange(len(q)), np.where(np.diff(q.lo) > 0.6)[0] + 1)):
                a.plot(v.ea, v[k], m, ls=ls, ms=3.8, lw=1.3 if l == "bcc_near" else 1, color=col, label=lab if i == 0 else None, mfc="white" if l == "bcc_far" else col)
                a.vlines(v.ea, v[k + "_lo"], v[k + "_hi"], color=col, lw=0.7, alpha=0.5)
    for a, lab, top in zip(ax, (r"Scattering strength η (units of $W_d/d^2$)", "Coupling constant λ", r"Fraction of compounds with $T_c\geq5$ K"), (14, 2.3, 1.22)):
        a.set(xlabel="Valence electrons per atom", ylabel=lab, xticks=range(3, 12), ylim=(0, top), xlim=(2.7, 11.4))
    ax[2].set_yticks([0, .25, .5, .75, 1])
    f.legend(*ax[0].get_legend_handles_labels(), loc="outside upper center", ncol=4, fontsize=6.3, columnspacing=1, handletextpad=0.4)
    ax[1].annotate("first max.\n(Nb)", (4.9, 1.05), xytext=(3.95, 1.98), ha="center", fontsize=6.3, color=B, linespacing=1.2)
    ax[1].annotate("renewed\nenhancement\n(Mo–Re, Mo–Tc)", (6.5, 0.78), xytext=(9.4, 1.35), ha="center", fontsize=6.3, color=B, linespacing=1.2, arrowprops=dict(arrowstyle="-", color=B, lw=0.6))
    ax[1].text(5.85, 0.05, "minimum (Mo, W)", ha="center", fontsize=6.3, color=B)
    ax[2].annotate("suppressed for\ndistant metals", (6.5, 0.26), xytext=(9.7, 0.62), ha="center", fontsize=6.3, color="#4F8DB8", linespacing=1.2, arrowprops=dict(arrowstyle="-", color="#7FB4D8", lw=0.6))
    tag(ax)
    return f


def sources(d, c):
    """Origin of strong coupling: at small λ through stronger scattering, at large λ through lattice softening; soft modes appear as extra low-frequency peaks."""
    b = d["bins"]
    f, axs = fig(h=128, nrows=2, ncols=2)
    ax = axs.ravel()
    x = b["lam"][0.5].to_numpy()
    a, w = ax[0], c["breakpoint"]
    for k, col, lab in (("eta", B, "scattering strength η"), ("phi", R, r"lattice stiffness $\Phi_{\mathrm{eff}}$")):
        a.plot(x, b[k][0.5], "o-", ms=3, color=col, label=lab)
        a.fill_between(x, b[k][0.25].astype(float), b[k][0.75].astype(float), color=col, alpha=0.15, lw=0)
    a.axvspan(w[1], w[2], color=O, alpha=0.3, lw=0)
    a.text(0.27, 24, "stronger scattering", ha="center", fontsize=6.8), a.text(1.5, 24, "softer lattice", ha="center", fontsize=6.8)
    a.set(xscale="log", yscale="log", xlabel="λ", ylabel=r"η, $\Phi_{\mathrm{eff}}$ (eV Å$^{-2}$)", ylim=(0.6, 32))
    a.minorticks_off(), a.set_xticks([0.1, 0.2, 0.5, 1, 2], ["0.1", "0.2", "0.5", "1", "2"]), a.set_yticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
    a.legend(loc="lower right")
    a = ax[1]
    for j, (k, col, lab) in enumerate((("eta", B, "stronger scattering"), ("Phi", R, "weaker bonds"), ("shape", O, "soft modes"), ("sel", "#999999", "selective coupling to modes"))):
        v = np.array([c[f"sh4_{k}_{q}"] for q in (0.1, 0.4, 0.8)])
        a.errorbar(np.arange(3) + 0.19 * (j - 1.5), v[:, 0], [v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="none", color=K, capsize=1.5, lw=0.7, zorder=3)
        a.bar(np.arange(3) + 0.19 * (j - 1.5), v[:, 0], 0.18, color=col, label=lab)
    v = np.array([c[f"stiff_{q}"]["Pg"] for q in (0.1, 0.4, 0.8)])
    a.errorbar(np.arange(3) - 0.05, v[:, 0], [v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="D", ms=3.2, mfc="white", color=K, lw=0.7, zorder=4, label="weaker bonds, without electronic weights")
    a.axhline(0, color=K, lw=0.6), a.set_xticks(range(3), ["weak\n(λ = 0.1–0.4)", "intermediate\n(λ = 0.4–0.8)", "strong\n(λ > 0.8)"])
    a.set(ylabel="Contribution to the increase of λ", ylim=(-0.12, 1.85), yticks=np.arange(0, 1.01, 0.25)), a.legend(loc="upper right", fontsize=6.3)
    a = ax[2]
    for k, col, m, ls, lab in (("roll", B, "o", "-", "all compounds"), ("roll_tm", "#777777", "s", "--", "transition-metal compounds")):
        v = d["at"][k]
        a.plot(v.lam, v.s, m, ls=ls, ms=3, color=col, label=lab)
        if k == "roll":
            a.fill_between(v.lam, v.lo, v.hi, color=B, alpha=0.18, lw=0)
    a.axvspan(w[1], w[2], color=O, alpha=0.3, lw=0), a.axhline(0, color=K, lw=0.6)
    for x0, x1, s in ((0.12, w[0], c["bp_slopes"][0]), (w[0], 1.75, c["bp_slopes"][1])):
        a.plot([x0, x1], [s, s], color=K, lw=1, ls=":", label="two-segment fit" if x0 < 0.2 else None)
    a.text(0.16, 0.12, "coupling follows\nthe scattering", fontsize=6.5, linespacing=1.3), a.text(1.72, 0.72, "coupling follows\nthe softening", fontsize=6.5, ha="right", linespacing=1.3)
    a.set(xscale="log", xlabel="λ", ylabel="Response of η to λ (d ln η / d ln λ)", ylim=(0, 1.35), xlim=(0.13, 1.8)), a.legend(loc="upper right")
    a.minorticks_off(), a.set_xticks([0.15, 0.3, 0.6, 1, 1.5], ["0.15", "0.3", "0.6", "1", "1.5"])
    a, s = ax[3], d["spec"]
    for (k, v), cc in zip([(k, v) for k, v in s.items() if k != "x"], plt.cm.viridis(np.linspace(0.05, 0.85, 4))):
        a.plot(s["x"], v[1], color=cc, label=f"λ = {k[0]:g}–{k[1]:g}" if k[1] < 4 else f"λ > {k[0]:g}")
    a.annotate("soft modes", (0.16, 1.55), xytext=(0.3, 1.78), fontsize=6.8, arrowprops=dict(arrowstyle="-", color=K, lw=0.6))
    a.set(xlabel=r"Frequency $\omega/\omega_{\max}$", ylabel=r"Normalized $\alpha^2F$", xlim=(0, 1.02), ylim=(0, 1.95))
    a.legend(loc="lower center")
    tag(ax)
    return f


def material_map(d, c):
    """Materials map: the temperature scale (bond strength and mass) and the coupling strength (filling and structure) together determine T_c."""
    u = d["u"]
    f, a = fig(150, 100)
    fam = {"TM": ("intermetallic compounds of transition metals", B), "BCN": ("borides, carbides, nitrides", O), "H": ("hydrides", P)}
    u = u[u.lam > 0.1]
    a.scatter(u.tc_max, u.lam, s=3, lw=0, color="#BBBBBB", alpha=0.5, rasterized=True, label="all other metals")
    for k, (lab, col) in fam.items():
        q = u[u.chem_family == k]
        a.scatter(q.tc_max, q.lam, s=4, lw=0, color=col, alpha=0.45, rasterized=True, label=lab)
    v = u[u.tc.notna() & (u.tc > 0)]
    g = np.geomspace(0.3, 3.2, 15)
    tau = np.array([(v.tc / v.tc_max)[(v.lam > x / 1.12) & (v.lam < x * 1.12)].median() for x in g])
    tau = np.exp(np.polyval(np.polyfit(np.log(g), np.log(tau), 3), np.log(g)))
    for T in (1, 5, 10, 20, 40):
        a.plot(T / tau, g, color=K, lw=0.7, ls="--")
        i = len(g) - 1 if T > 1 else int(np.argmin(np.abs(T / tau - 7.4)))
        a.annotate(rf"$T_c$ = {T} K" if T == 5 else f"{T} K", (T / tau[i], g[i]), xytext=(0, 3), textcoords="offset points", fontsize=6.8, ha="center", va="bottom")
    z = u.set_index(["formula", "spacegroup"])
    for (k, sg), (nm, o, new) in MAP.items():
        r = z.loc[(k, sg)]
        r = r.iloc[0] if isinstance(r, pd.DataFrame) else r
        q = c.get("case_" + k)  # same spectrum as used for the tables
        r = pd.Series({"tc_max": 0.1827 * np.sqrt(q["W"]) * 11.604518, "lam": q["lam"]}) if q else r
        a.plot(r.tc_max, r.lam, "*" if new else "o", ms=7 if new else 4.2, color=R if new else K, mec="white", mew=0.5, zorder=5)
        a.annotate(nm, (r.tc_max, r.lam), xytext=o, textcoords="offset points", fontsize=6.8, color=R if new else K, zorder=6, path_effects=[pe.withStroke(linewidth=1.8, foreground="white")])
    a.set(xscale="log", yscale="log", xlim=(7, 260), ylim=(0.12, 4.2), xlabel=r"Temperature scale $T_c^{\max}$ (K): stronger bonds, lighter atoms →", ylabel="Coupling constant λ: band filling, structure →")
    a.set_xticks([10, 20, 50, 100, 200], ["10", "20", "50", "100", "200"]), a.set_yticks([0.2, 0.5, 1, 2], ["0.2", "0.5", "1", "2"]), a.minorticks_off()
    a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, markerscale=3, handletextpad=0.1, columnspacing=1, fontsize=6.5)
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True), ap.add_argument("--claims", required=True), ap.add_argument("--out", required=True, type=Path), ap.add_argument("--only", default="")
    a = ap.parse_args()
    d, c = pickle.load(open(a.data, "rb")), json.loads(Path(a.claims).read_text(encoding="utf-8"))
    d["at"] = pickle.load(open(Path(a.data).with_name("atomic_fig.pkl"), "rb"))
    c |= json.loads(Path(a.claims).with_name("atomic_claims.json").read_text(encoding="utf-8")) | json.loads(Path(a.claims).with_name("robust_claims.json").read_text(encoding="utf-8")) | json.loads(Path(a.claims).with_name("sensitivity_claims.json").read_text(encoding="utf-8")) | json.loads(Path(a.claims).with_name("controls_claims.json").read_text(encoding="utf-8")) | json.loads(Path(a.claims).with_name("candidates_claims.json").read_text(encoding="utf-8"))
    d["mat"], d["bin"] = (pd.read_csv(Path(a.claims).with_name(n)) for n in ("matthias.csv", "binary_band.csv"))
    d["dos"] = pd.read_csv(Path(a.claims).with_name("band_dos.csv"))
    a.out.mkdir(parents=True, exist_ok=True)
    for i, fn in enumerate((mechanism, transfer, periodic, scale, shape, tightbinding, relation, lattice, sources, material_map, cases, experiment, discovery), 1):
        if a.only and str(i) not in a.only.split(","):
            continue
        g = fn(d, c)
        g.savefig(a.out / f"fig{i:02d}.pdf", dpi=400, metadata={"CreationDate": None})
        plt.close(g)
    print("OK")


if __name__ == "__main__":
    main()
