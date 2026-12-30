"""Per-entry calculations: spectral moments, Eliashberg Tc, functional derivative, element-resolved coupling and isotope coefficients.

Usage: python -m epmech.run --lib <ephdb directory> --work <directory containing bee/bete/bercx.pkl> --out results [--procs 16]

Output: entries.parquet (one row per entry), elements.parquet (one row per entry and element), curves.npz (normalized spectra and derivatives for averaging by chemical family), run_meta.json (counts of the exclusions).
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from .eliashberg import Solver, isotope
from .moments import allen_dynes, ceiling, clean, moments, partition

LOST_MAX = 0.01
TC_MIN = 0.3  # entries with an Allen–Dynes Tc (K) below this are not solved
XG = np.linspace(0.02, 1.2, 119)  # ω/ω_max grid


def one(job):
    e, w, a, wp, Fk, M, el, mus = job
    r = {"entry": e}
    w, a, r["lost"] = clean(w, a)
    if len(w) < 10 or not a.max() > 0:
        return {**r, "status": "no_spectrum"}, [], None
    m = moments(w, a)
    r.update(m)
    r["wmax"] = w[a > 1e-3 * a.max()].max()
    if r["lost"] > LOST_MAX:
        return {**r, "status": "negative_part"}, [], None
    for mu in mus:
        k = f"{round(mu * 100):03d}"
        r[f"tc_ad_{k}"], r[f"tc_mc_{k}"] = float(allen_dynes(m["lam"], m["wlog"], m["w2"], mu)), float(allen_dynes(m["lam"], m["wlog"], m["w2"], mu, corrections=False))
    r["tc_max"] = float(ceiling(m["W"]))
    cum = np.r_[0, np.cumsum((a / w)[:-1] * np.diff(w))]
    r["w_half"] = float(np.interp(0.5, cum / cum[-1], w))  # half of λ comes from below this frequency
    parts = partition(w, a, wp, Fk) if Fk is not None else None
    els, curve = [], None
    if r["tc_ad_010"] > TC_MIN:
        for mu in mus:
            try:
                r[f"tc_{round(mu * 100):03d}"] = Solver(w, a, mu).tc()
            except (RuntimeError, ValueError) as x:
                return {**r, "status": f"solver:{type(x).__name__}"}, [], None
        s, T = Solver(w, a, 0.10), r["tc_010"]
        if T > 0:
            R = s.derivative(T)
            r["iso"] = float(isotope(w, a, R, T)[0])
            r["w_opt"] = float(w[np.argmax(R)])
            c = np.r_[0, np.cumsum((a * R)[:-1] * np.diff(w))]
            r["w_half_tc"] = float(np.interp(0.5, c / c[-1], w))
            r["R_int"] = float(np.trapezoid(a * R, w) / T)
            curve = (np.interp(XG * r["wmax"], w, a, right=0) * r["wmax"] / m["area"], np.interp(XG * r["wmax"], w, a * R, right=0) * r["wmax"] / np.trapezoid(a * R, w))
            if parts is not None:
                iso_k, tc_k = isotope(w, parts, R, T), np.trapezoid(parts * R, w, axis=1) / np.trapezoid(a * R, w)
    if parts is not None:
        lk, Wk = 2 * np.trapezoid(parts / w, w, axis=1), 2 * np.trapezoid(parts * w, w, axis=1)
        for z in sorted(set(el)):
            i = [j for j, x in enumerate(el) if x == z]
            d = {"entry": e, "element": z, "n": len(i), "mass": float(np.mean(M[i])), "lam": lk[i].sum(), "W": Wk[i].sum(), "eta": float((M[i] * Wk[i]).sum())}
            if curve is not None:
                d.update(iso=iso_k[i].sum(), tc_share=tc_k[i].sum())
            els.append(d)
        r["eta"] = float((M * Wk).sum())
    return {**r, "status": "ok"}, els, curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True), ap.add_argument("--work", required=True), ap.add_argument("--out", required=True), ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    from pymatgen.core import Composition, Element, Structure

    t0, work = time.time(), Path(a.work)
    d = pd.read_parquet(Path(a.lib) / "ephdb_v1.parquet")
    d = d[d.is_primary & d.label_ok]
    meta = {"usable_entries": len(d), "no_spectrum": int((~d.has_spectrum).sum()), "table_integral_mismatch": int((d.has_spectrum & d.table_mismatch).sum())}
    d = d[d.has_spectrum & ~d.table_mismatch].reset_index(drop=True)
    P = pickle.load(open(work / "bee.pkl", "rb")) | pickle.load(open(work / "bete.pkl", "rb"))
    amu = np.array([float(Element.from_Z(z).atomic_mass) for z in range(1, 95)])
    jobs, nop = [], 0
    for r in d.itertuples():
        wp = Fk = M = el = None
        p = P.get(r.entry)
        if p is not None and p["F"].max() > 0:
            wp, Fk = p["wp"], p["Fk"]
            if "M" in p:
                M = p["M"]
                el = [Element.from_Z(int(np.argmin(np.abs(amu - x))) + 1).symbol for x in M]
            else:
                st = Structure.from_file(Path(a.lib) / "raw/bete_net/structures" / f"{p['name']}.cif")
                el, M = [s.specie.symbol for s in st], np.array([float(s.specie.atomic_mass) for s in st])
                if st.composition.reduced_formula != Composition(r.formula).reduced_formula:
                    raise ValueError(f"structure file does not match the entry: {r.entry}")
            if len(M) != len(Fk):
                nop, wp, Fk, M, el = nop + 1, None, None, None, None
        jobs.append((r.entry, r.a2f_freq_meV, r.a2f, wp, Fk, M, el, (0.10, 0.13)))
    meta["projection_atom_mismatch"] = nop
    with Pool(a.procs) as pool:
        res = pool.map(one, jobs, chunksize=16)
    E = pd.DataFrame([x[0] for x in res]).merge(d[["entry", "struct_uid", "source", "source_family", "formula", "n_sites", "spacegroup", "protocol_tag", "dyn_stable", "cif"]], on="entry")
    meta["status"] = E.status.value_counts().to_dict()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    E.to_parquet(out / "entries.parquet", index=False)
    pd.DataFrame([y for x in res for y in x[1]]).to_parquet(out / "elements.parquet", index=False)
    k = [i for i, x in enumerate(res) if x[2] is not None]
    np.savez_compressed(out / "curves.npz", entry=np.array([res[i][0]["entry"] for i in k]), x=XG, a2f=np.array([res[i][2][0] for i in k], np.float32), tc=np.array([res[i][2][1] for i in k], np.float32))
    meta["seconds"] = round(time.time() - t0)
    (out / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(meta)


if __name__ == "__main__":
    main()
