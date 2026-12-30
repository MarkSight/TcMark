"""Elemental DFT d-band widths: difference of the pure d levels X₃ (bottom, d_xy) and X₅ (top, d_yz/d_zx) at the X point of fcc.

Volumes are the fcc equilibrium volumes of nonmagnetic PBEsol (third-order Birch–Murnaghan, 6 volumes), consistent with the functional and the nonmagnetic reference state of the spectral databases; q=−dlnW_d/dlnd is obtained from ±6% around the equilibrium volume.
The ratio of (X₅−X₃) to √(12μ₂) of the canonical d band converts to the rectangular band width.

Usage (requires Quantum ESPRESSO pw.x and projwfc.x): python -m epmech.dwidth --work <directory> --vol <initial volume csv: element,vol> --pseudo <UPF directory> --out results/dwidth.csv
Set the environment variable EPM_MPIRUN to use another MPI launcher or a wrapper (default mpirun).
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
from multiprocessing.pool import ThreadPool
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Element

MPIRUN = os.environ.get("EPM_MPIRUN", "mpirun")  # for a GPU build of pw.x, point this to a wrapper that also provides the paths of pw.x and projwfc.x


def canonical_ratio():
    """Canonical fcc d band: (X₅−X₃)/√(12μ₂), nearest neighbors only, independent of the decay parameter."""
    from .dband import hop, neighbours
    R = np.array(neighbours("fcc")[0])
    t = np.array([hop(r) for r in R])
    k = 2 * np.pi * np.array([0, 0, 1]) / np.sqrt(2)  # X point, a=√2
    H = np.einsum("r,rab->ab", np.cos(R @ k), t)
    e = np.diag(H)  # diagonal at X: xy, yz, zx, x²−y², 3z²−r²
    assert abs(H - np.diag(e)).max() < 1e-9 * abs(e).max() and abs(e[1] - e[2]) < 1e-9
    mu2 = np.trace(np.einsum("rab,rbc->ac", t, t)) / 5
    return (e[1] - e[0]) / np.sqrt(12 * mu2), mu2


def pw(el, vol, pseudo, nk, calc="scf"):
    """pw.x input for nonmagnetic fcc with PBEsol (same functional as the spectral databases); calc=bands computes only Γ and X."""
    a = (4 * vol) ** (1 / 3)
    k = f"K_POINTS automatic\n {nk} {nk} {nk} 0 0 0\n" if calc == "scf" else "K_POINTS tpiba\n 2\n 0 0 0 1\n 0 0 1 1\n"
    return (f"&control\n calculation='{calc}', prefix='x', outdir='./o', pseudo_dir='{pseudo}'\n/\n"
            f"&system\n ibrav=2, a={a:.5f}, nat=1, ntyp=1, ecutwfc=90, ecutrho=360, input_dft='PBESOL', occupations='smearing', smearing='mv', degauss=0.02, nbnd=16\n/\n"
            f"&electrons\n conv_thr=1e-9\n/\nATOMIC_SPECIES\n {el} {float(Element(el).atomic_mass)} {el}.upf\nATOMIC_POSITIONS crystal\n {el} 0 0 0\n{k}")


def call(d, exe, f, text=None):
    if text is not None:
        if (d / f"{f}.in").exists() and (d / f"{f}.in").read_text() == text and (d / f"{f}.out").exists() and "JOB DONE" in (out := (d / f"{f}.out").read_text()) and "scf" not in f:
            return out  # restart: a volume-scan run already finished with the same input is not repeated
        (d / f"{f}.in").write_text(text)
    with open(d / f"{f}.out", "w") as o:
        subprocess.run([MPIRUN, "-np", "1", exe, "-in", f"{f}.in"], cwd=d, stdout=o, stderr=subprocess.STDOUT, check=True, timeout=1200)
    return (d / f"{f}.out").read_text()


def birch(V, E):
    """Third-order Birch–Murnaghan: cubic polynomial of E in V^(−2/3); returns the equilibrium volume."""
    x = np.asarray(V) ** (-2 / 3)
    c = np.polyfit(x - x.mean(), E, 3)
    r = np.roots(np.polyder(c))
    r = r[np.isreal(r)].real
    r = r[np.polyval(np.polyder(c, 2), r) > 0] + x.mean()
    r = r[(r > x.min()) & (r < x.max())]
    if len(r) != 1:
        raise ValueError("equilibrium volume lies outside the scanned range")
    return float(r[0] ** -1.5)


def eos(j):
    el, v0, work, pseudo = j
    d = work / el / "eos"
    d.mkdir(parents=True, exist_ok=True)
    for k in range(4):  # if the minimum falls on the scan boundary, rescan centered there (the equilibrium volume of nonmagnetic Fe is far below experiment)
        V = v0 * np.linspace(0.90, 1.14, 6)
        E = [float(re.findall(r"!\s+total energy\s+=\s+(-?[\d.]+)", call(d, "pw.x", f"{'abc'[k - 1] if k else ''}v{i}", pw(el, v, pseudo, 12)))[-1]) for i, v in enumerate(V)]
        m = int(np.argmin(E))
        if 0 < m < 5:
            return birch(V, E)
        v0 = V[m]
    raise ValueError(f"{el}: equilibrium volume still on the scan boundary after four shifts")


def run(j):
    el, vol, d, pseudo = j
    d.mkdir(parents=True, exist_ok=True)
    call(d, "pw.x", "scf", pw(el, vol, pseudo, 10))
    call(d, "pw.x", "nscf", pw(el, vol, pseudo, 10, "bands"))
    call(d, "projwfc.x", "proj", "&projwfc\n prefix='x', outdir='./o', filproj='p', lsym=.false.\n/\n")
    s = (d / "proj.out").read_text()
    st = {int(m[1]): (int(m[2]), int(m[3])) for m in re.finditer(r"state #\s*(\d+): atom\s+\d+ \(\S+\s*\), wfc\s+\d+ \(l=(\d) m=\s*(\d)\)", s)}
    x = s.split(" k = ")[2]
    lev = []
    for m in re.finditer(r"e\(\s*\d+\) =\s*(-?[\d.]+) eV ====\s*\n(.*?)\|psi\|", x, re.S):
        w = np.zeros(5)
        for c, i in re.findall(r"([\d.]+)\*\[#\s*(\d+)\]", m[2]):
            if st[int(i)][0] == 2:
                w[st[int(i)][1] - 1] += float(c)
        lev.append((float(m[1]), w))
    # order of the d orbitals in QE: 1 z², 2 zx, 3 zy, 4 x²−y², 5 xy
    pick = lambda idx: max(lev, key=lambda v: v[1][idx].sum())  # noqa: E731
    e3, w3 = pick([4])
    e5, w5 = pick([1, 2])
    return {"element": el, "vol": vol, "X5_X3": e5 - e3, "wX3": w3[4], "wX5": w5[[1, 2]].sum()}


def main():
    ap = argparse.ArgumentParser()
    for k in ("work", "vol", "pseudo", "out"):
        ap.add_argument("--" + k, required=True, type=Path)
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    v = pd.read_csv(a.vol)
    ratio, mu2 = canonical_ratio()
    with ThreadPool(a.jobs) as p:
        V0 = p.map(eos, [(e, x, a.work, a.pseudo) for e, x in zip(v.element, v.vol)], chunksize=1)
        L = p.map(run, [(e, x * s, a.work / e / f"s{s}", a.pseudo) for e, x in zip(v.element, V0) for s in (0.94, 1.0, 1.06)], chunksize=1)
    L = pd.DataFrame(L)
    r = L.iloc[1::3].reset_index(drop=True)
    r["d"] = (r.vol * np.sqrt(2)) ** (1 / 3)
    r["Wd"] = r.X5_X3 / ratio
    r["q"] = -np.log(L.X5_X3[2::3].to_numpy() / L.X5_X3[0::3].to_numpy()) / (np.log(1.06 / 0.94) / 3)
    r["vol_exp"] = [float(Element(e).molar_volume) / 0.602214076 for e in r.element]  # experimental molar volume (Å³/atom), for the sensitivity to the volume convention
    r.round(4).to_csv(a.out, index=False, lineterminator="\n")
    print("canonical ratio", ratio)
    print(r.round(3).to_string())


if __name__ == "__main__":
    main()
