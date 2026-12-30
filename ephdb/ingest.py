"""Public sources -> ephdb/v1 records. One streaming reader (generator) per source; the whole library is never held in memory.

Convention: where a spectrum exists, the labels are integrated from it and the tabulated values are kept only as check columns;
without a spectrum the tabulated values are used; protocol fields that cannot be read are written as unknown.
"""

from __future__ import annotations

import io
import json
import math
from collections.abc import Iterator
from pathlib import Path

import ijson
from ijson.common import ObjectBuilder
from pymatgen.core import Lattice, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from .derive import KB_MEV_PER_K, moments_from_spectrum
from .schema import PROTOCOL_FIELDS, UNKNOWN, EphRecord, validate_record

RY_MEV = 13605.693122994  # 1 Ry in meV
MISMATCH_TOL = 0.05


def _proto(**kw) -> dict:
    p = {k: UNKNOWN for k in PROTOCOL_FIELDS}
    p.update(kw)
    return p


# ---- Structures -------------------------------------------------------------------------------

def to_primitive_cif(s: Structure) -> tuple[str, str, int, int]:
    """Return (primitive-cell CIF text, reduced formula, atoms in the primitive cell, space group number; 0 on failure)."""
    p = s.get_primitive_structure()
    try:
        sg = int(SpacegroupAnalyzer(p, symprec=0.1).get_space_group_number())
    except Exception:  # noqa: BLE001 - a failed symmetry analysis keeps the record with 0 (unknown)
        sg = 0
    return p.to(fmt="cif"), p.composition.reduced_formula, len(p), sg


def structure_from_cif_text(text: str) -> Structure:
    return Structure.from_str(text, fmt="cif")


def structure_from_jarvis(atoms: dict) -> Structure:
    return Structure(Lattice(atoms["lattice_mat"]), atoms["elements"], atoms["coords"], coords_are_cartesian=bool(atoms.get("cartesian", False)))


# ---- Labels -------------------------------------------------------------------------------

def _finite(x) -> float:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return math.nan
    return x if math.isfinite(x) else math.nan


def make_labels(freq_meV, a2f, lam_t, wlog_t_K, w2_t_K) -> dict:
    """With a spectrum, integrate it; otherwise use the tabulated values. Tabulated values are stored separately; a relative difference > 5% sets table_mismatch."""
    lam_t, wlog_t_K, w2_t_K = _finite(lam_t), _finite(wlog_t_K), _finite(w2_t_K)
    has = freq_meV is not None and len(freq_meV) > 1 and len(freq_meV) == len(a2f)
    if has:
        m = moments_from_spectrum(freq_meV, a2f)
        lam, wl, w2 = m.lam, m.wlog_K, m.w2_K
        mism = any(
            math.isfinite(t) and math.isfinite(v) and t > 0 and abs(v - t) / t > MISMATCH_TOL
            for v, t in ((lam, lam_t), (wl, wlog_t_K))
        )
        origin = "spectrum"
    else:
        lam, wl, w2, mism, origin = lam_t, wlog_t_K, w2_t_K, False, "table"
    return dict(lam=lam, wlog_K=wl, w2_K=w2, label_origin=origin, has_spectrum=bool(has),
                lam_table=lam_t, wlog_table_K=wlog_t_K, w2_table_K=w2_t_K, table_mismatch=mism,
                a2f_freq_meV=[float(x) for x in freq_meV] if has else [], a2f=[float(x) for x in a2f] if has else [])


def _record(*, source, family, source_id, tag, structure, protocol, note, license, license_basis, labels, dyn="unknown", primary=True, extra=None):
    cif, formula, n, sg = to_primitive_cif(structure)
    r = EphRecord(
        rec_id=f"{source}:{source_id}:{tag}", source=source, source_family=family, source_id=str(source_id), protocol_tag=tag,
        cif=cif, formula=formula, n_sites=n, spacegroup=sg, protocol=protocol, protocol_note=note,
        license=license, license_basis=license_basis, dyn_stable=dyn, is_primary=primary,
        extra=json.dumps(extra or {}, ensure_ascii=False), **labels,
    )
    validate_record(r)
    return r


# ---- JARVIS -----------------------------------------------------------------------------

JARVIS_PROTO = _proto(functional="PBEsol", pseudo="GBRV", code="Quantum ESPRESSO DFPT", smearing="0.05Ry", method="DFPT-interpolated-gaussian")
JARVIS_NOTE = "arXiv:2205.00060 §3.2: QE DFPT + GBRV + PBEsol (main text); the 0.05 Ry smearing is taken from the benchmark of Fig. 2 of the paper and from the HF-1 record, not verified entry by entry; k and q grids are converged per material and are not given in the data file"
JARVIS_LICENSE = dict(license=UNKNOWN, license_basis="the license field of the figshare 21370572 metadata is empty")


def read_jarvis(path: Path, dim: str = "3d") -> Iterator[EphRecord]:
    src = f"jarvis_{dim}"
    with open(path, encoding="utf8") as f:
        data = json.load(f)  # 25 MB, read at once
    for r in data:
        lab = make_labels(r["a2F_original_x"], r["a2F_original_y"], r["lamb"], r["wlog"], math.nan)
        yield _record(
            source=src, family="nist", source_id=r["jid"], tag="std", structure=structure_from_jarvis(r["atoms"]),
            protocol=dict(JARVIS_PROTO, pressure_gpa=str(r.get("press", UNKNOWN)).replace(" GPa", "")), note=JARVIS_NOTE,
            labels=lab, dyn="true" if r["stability"] == "stable" else ("false" if r["stability"] == "unstable" else UNKNOWN),
            extra={"tc_table_K": _finite(r.get("Tc")), "dim": dim}, **JARVIS_LICENSE,
        )


# ---- Columnar JSON (BETE-NET, BEE-NET): stream only the needed columns ----------------------------------------

def read_columns(path: Path, wanted: set[str]) -> dict[str, dict]:
    """database.json is {column: {row: value}}; the ijson event stream builds only the wanted columns and merely counts brackets in the others."""
    out: dict[str, dict] = {}
    with open(path, "rb") as f:
        builder = None
        depth = 0
        cur = None
        for event, value in ijson.basic_parse(f, use_float=True):
            if builder is None:
                if event == "map_key" and depth == 1:
                    cur = value
                elif event in ("start_map", "start_array"):
                    depth += 1
                    if depth == 2 and cur in wanted:
                        builder = ObjectBuilder()
                        builder.event(event, value)
                elif event in ("end_map", "end_array"):
                    depth -= 1
            else:
                builder.event(event, value)
                if event in ("start_map", "start_array"):
                    depth += 1
                elif event in ("end_map", "end_array"):
                    depth -= 1
                    if depth == 1:
                        out[cur] = builder.value
                        builder = None
    return out


BETE_PROTO = _proto(functional="PBEsol", pseudo="SG15 (NC)", code="Quantum ESPRESSO", kgrid="k density 40 1/Å", qgrid="q density 15 1/Å", smearing="0.02Ry", method="DFPT")
BETE_NOTE = "Verified against the full text of arXiv:2401.16611: PBEsol, k density 40 Å⁻¹, q density 15 Å⁻¹, smearing 0.02 Ry; §IV.A: SG15 pseudopotentials for phonons and electron-phonon coupling (PseudoDojo only for the electronic density of states); cutoff energy not verified"
BETE_LICENSE = dict(license="unknown", license_basis="the LICENSE of the GitHub repository henniggroup/BETE-NET is Apache-2.0 (covering the repository code); no separate data license is stated for database.json")


def read_bete(db_path: Path, structures_dir: Path) -> Iterator[EphRecord]:
    c = read_columns(db_path, {"Freq_meV", "a2F", "lambda", "w_log", "w_sq", "comp_name"})
    for k in c["comp_name"]:
        cif = (structures_dir / f"{k}.cif").read_text()
        wsq = _finite(c["w_sq"][k])
        lab = make_labels(c["Freq_meV"][k], c["a2F"][k], c["lambda"][k], _finite(c["w_log"][k]) / KB_MEV_PER_K,
                          math.sqrt(wsq) / KB_MEV_PER_K if wsq > 0 else math.nan)
        yield _record(source="bete_net", family="hennig", source_id=c["comp_name"][k], tag="std", structure=structure_from_cif_text(cif),
                      protocol=BETE_PROTO, note=BETE_NOTE, labels=lab, dyn="true", extra={"row": k}, **BETE_LICENSE)


MARQUES_PROTO = _proto(functional="PBEsol", pseudo="PseudoDojo stringent (NC, scalar-relativistic)", code="Quantum ESPRESSO 6.8/7.1",
                       kgrid="1500 points per reciprocal atom (rounded to even), fine grid four times denser along each direction", qgrid="half of the k grid", soc="no", ecut="maximum of the PseudoDojo high-accuracy hints",
                       method="DFPT double grid + Methfessel-Paxton smearing")
MARQUES_NOTE = ("Cerqueira et al., arXiv:2307.10728 §VI.1–2. The data file gives only the smearing index (sigma_2, sigma_5); "
                "the corresponding Ry values are not verified, so smearing records the index; the final value in the paper is 0.05 Ry")
MARQUES_LICENSE = dict(license="CC-BY-4.0", license_basis="metadata of Materials Cloud record 3kbt5-r3n56 (source data); the card of the HF copy states no license")


def read_beenet(db_path: Path, structures_dir: Path) -> Iterator[EphRecord]:
    cols = {"index", "ID", "a2F_Freq_meV_sigma_2", "a2F_sigma_2", "a2F_Freq_meV_sigma_5", "a2F_sigma_5"}
    for s in ("2", "5"):
        cols |= {f"ACH_lambda_sigma_{s}", f"ACH_w_log_sigma_{s}", f"ACH_w_sq_sigma_{s}"}
    c = read_columns(db_path, cols)
    for k in c["ID"]:
        st = structure_from_cif_text((structures_dir / f"{c['index'][k]}.cif").read_text())
        for s in ("2", "5"):
            wsq = _finite(c[f"ACH_w_sq_sigma_{s}"][k])
            lab = make_labels(c[f"a2F_Freq_meV_sigma_{s}"][k], c[f"a2F_sigma_{s}"][k], c[f"ACH_lambda_sigma_{s}"][k],
                              _finite(c[f"ACH_w_log_sigma_{s}"][k]) / KB_MEV_PER_K, math.sqrt(wsq) / KB_MEV_PER_K if wsq > 0 else math.nan)
            yield _record(source="beenet_hf", family="marques", source_id=c["ID"][k], tag=f"sigma{s}", structure=st,
                          protocol=dict(MARQUES_PROTO, smearing=f"series-index-{s}"), note=MARQUES_NOTE, labels=lab,
                          primary=(s == "2"), extra={"row": k, "index": c["index"][k]}, **MARQUES_LICENSE)


# ---- Bercx (Materials Cloud 0kqen-w8h90, extract produced by fetch_bercx) ------------------------

BERCX_Q_ORDER = ("q0.3", "q0.5", "q0.7")  # finest first; the finest one is the primary protocol
BERCX_LICENSE = dict(license="CC-BY-4.0", license_basis="rights field of the metadata of Materials Cloud record 0kqen-w8h90")
BERCX_QE_PROTO = _proto(functional="PBEsol", pseudo="SSSP PBEsol efficiency v1.1", code="Quantum ESPRESSO ph.x", kgrid="double grid, k twice as dense as q (kpoints_factor=2)",
                        smearing="0.02Ry", soc="no", ecut="SSSP recommended (e.g. 60/480 Ry for CdV3)", method="DFPT interpolation (electron_phonon=interpolated)")
BERCX_QE_NOTE = ("arXiv:2503.10943 and the inputs in the AiiDA archive: el_ph_sigma=0.02 Ry (smearing index 1, i.e. a2F.dos1), 10 smearings from 0.02 to 0.20 Ry, "
                 "all λ and ω_ln stored in extra; the q-point distances 0.7/0.5/0.3 Å⁻¹ are the protocol levels; experimental structures from MC3D, further relaxation not verified")
def _bercx_structure(s: dict) -> Structure:
    return Structure(Lattice(s["cell"]), s["species"], s["cart"], coords_are_cartesian=True)


def read_bercx_qe(path: Path) -> Iterator[EphRecord]:
    """jsonl (optionally gz). For each structure (source database + id) the finest q level is the primary protocol; workchains whose status is not ok are not ingested."""
    import gzip

    op = gzip.open if str(path).endswith(".gz") else open
    rows = []
    with op(path, "rt", encoding="utf8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("status") == "ok":
                rows.append(r)
    best: dict[str, str] = {}
    for r in rows:
        k = f"{r['source_db']}-{r['source_id']}"
        if k not in best or BERCX_Q_ORDER.index(r["q"]) < BERCX_Q_ORDER.index(best[k]):
            best[k] = r["q"]
    for r in rows:
        k = f"{r['source_db']}-{r['source_id']}"
        first = r["lambda_rows"][0]
        f_meV = [x * RY_MEV for x in r.get("a2f_freq_Ry", [])]
        lab = make_labels(f_meV or None, r.get("a2f") or None, first["lam"], first["wlog_K"], math.nan)
        extra = {"lambda_by_sigma": r["lambda_rows"], "mc3d_source": r["source_db"]}
        yield _record(source="bercx_qe", family="bercx", source_id=k, tag=r["q"], structure=_bercx_structure(r["structure"]),
                      protocol=dict(BERCX_QE_PROTO, qgrid=f"distance {r['q'][1:]} 1/Å"), note=BERCX_QE_NOTE, labels=lab,
                      primary=(r["q"] == best[k]), extra=extra, **BERCX_LICENSE)
