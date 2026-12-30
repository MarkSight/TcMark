"""Deduplication by structure matching and noise-floor statistics. Small examples checked by hand."""
import math

import numpy as np
import pandas as pd
import pytest
from pymatgen.core import Lattice, Structure

from ephdb.dedup import (
    cluster_entries,
    noise_floor,
    pair_table,
    rel_diff,
    reduced_key,
    summarize,
)


def fcc_al(a=4.05, conventional=False):
    if conventional:
        return Structure.from_spacegroup("Fm-3m", Lattice.cubic(a), ["Al"], [[0, 0, 0]])
    return Structure(Lattice.from_parameters(a / 2**0.5, a / 2**0.5, a / 2**0.5, 60, 60, 60), ["Al"], [[0, 0, 0]])


def bcc_al(a=3.2):
    return Structure(Lattice.cubic(a), ["Al", "Al"], [[0, 0, 0], [0.5, 0.5, 0.5]])


def rocksalt(a=5.64, conventional=True):
    s = Structure.from_spacegroup("Fm-3m", Lattice.cubic(a), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    return s if conventional else s.get_primitive_structure()


def cscl_nacl(a=3.5):
    return Structure(Lattice.cubic(a), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])


def test_reduced_key_uses_primitive_cell_and_reduced_formula():
    assert reduced_key(fcc_al(conventional=True)) == reduced_key(fcc_al()) == "Al|1"
    assert reduced_key(rocksalt()) == "NaCl|2"
    assert reduced_key(cscl_nacl()) == "NaCl|2"  # same key, told apart by matching


def test_clusters_hand_checked():
    entries = {
        "A": fcc_al(),                     # fcc primitive cell
        "B": fcc_al(conventional=True),    # same fcc, 4-atom conventional cell
        "C": fcc_al(a=4.15),               # fcc, 7.6% larger volume (lattice difference of the order of PBE vs PBEsol)
        "D": bcc_al(),                     # bcc: a different structure
        "E": rocksalt(conventional=True),  # rock-salt NaCl, 8-atom conventional cell
        "F": rocksalt(a=5.70, conventional=False),  # same rock salt, primitive cell
        "G": cscl_nacl(),                  # CsCl-type NaCl: same formula, different structure
    }
    uid, pairs = cluster_entries(entries)
    assert uid["A"] == uid["B"] == uid["C"]
    assert uid["E"] == uid["F"]
    assert len({uid["A"], uid["D"], uid["E"], uid["G"]}) == 4
    matched = {frozenset((a, b)) for a, b, _ in pairs}
    assert frozenset(("A", "B")) in matched and frozenset(("E", "F")) in matched
    assert frozenset(("A", "D")) not in matched and frozenset(("E", "G")) not in matched
    rms = {frozenset((a, b)): r for a, b, r in pairs}
    assert rms[frozenset(("A", "B"))] < 1e-6   # identical structures, zero displacement
    assert rms[frozenset(("A", "C"))] < 1e-6   # volume scaling only, zero displacement


def test_site_order_and_species_permutation_do_not_matter():
    s1 = Structure(Lattice.cubic(4.0), ["Mg", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    s2 = Structure(Lattice.cubic(4.0), ["O", "Mg"], [[0.5, 0.5, 0.5], [0, 0, 0]])
    uid, pairs = cluster_entries({"x": s1, "y": s2})
    assert uid["x"] == uid["y"]


def test_uid_is_stable_under_insertion_order():
    a = {"A": fcc_al(), "D": bcc_al()}
    b = {"D": bcc_al(), "A": fcc_al()}
    assert cluster_entries(a)[0] == cluster_entries(b)[0]


def test_rel_diff_definition():
    assert rel_diff(0.5, 0.6) == pytest.approx(0.1 / 0.55)
    assert rel_diff(0.6, 0.5) == rel_diff(0.5, 0.6)
    assert rel_diff(1.0, 1.0) == 0.0


def _records():
    # cluster u1: marques 0.50 (primary), nist 0.60 (primary), hennig 0.55 (primary); another marques smearing 0.80 (not primary)
    rows = [
        dict(rec_id="m2", entry="M", struct_uid="u1", source="beenet", source_family="marques", is_primary=True, lam=0.50, wlog_K=200.0, w2_K=220.0, label_ok=True),
        dict(rec_id="m5", entry="M", struct_uid="u1", source="beenet", source_family="marques", is_primary=False, lam=0.80, wlog_K=180.0, w2_K=200.0, label_ok=True),
        dict(rec_id="j", entry="J", struct_uid="u1", source="jarvis_3d", source_family="nist", is_primary=True, lam=0.60, wlog_K=220.0, w2_K=240.0, label_ok=True),
        dict(rec_id="h", entry="H", struct_uid="u1", source="bete_net", source_family="hennig", is_primary=True, lam=0.55, wlog_K=210.0, w2_K=230.0, label_ok=True),
        dict(rec_id="x", entry="X", struct_uid="u2", source="jarvis_3d", source_family="nist", is_primary=True, lam=0.30, wlog_K=100.0, w2_K=110.0, label_ok=True),
        dict(rec_id="bad", entry="B", struct_uid="u1", source="bercx_qe", source_family="bercx", is_primary=True, lam=math.nan, wlog_K=100.0, w2_K=110.0, label_ok=False),
    ]
    return pd.DataFrame(rows)


def test_cross_family_pairs_use_primary_records_and_skip_bad_labels():
    recs = _records()
    rms = {frozenset(("M", "J")): 0.01, frozenset(("M", "H")): 0.03, frozenset(("J", "H")): 0.2}
    cross, intra = pair_table(recs, rms)
    assert len(cross) == 3                      # M-J, M-H, J-H; non-primary protocols and bad labels stay out of cross-family pairs
    assert set(cross.family_pair) == {"marques|nist", "hennig|marques", "hennig|nist"}
    row = cross.set_index("family_pair").loc["marques|nist"]
    assert row.lam_rel == pytest.approx(0.1 / 0.55)
    assert row.wlog_rel == pytest.approx(20.0 / 210.0)
    assert row.rms_dist == 0.01
    # same family, different protocols: m2 and m5 of M
    assert len(intra) == 1
    assert intra.iloc[0].lam_rel == pytest.approx(0.3 / 0.65)


def test_summarize_and_noise_floor_hand_values():
    recs = _records()
    rms = {frozenset(("M", "J")): 0.01, frozenset(("M", "H")): 0.03, frozenset(("J", "H")): 0.2}
    cross, intra = pair_table(recs, rms)
    s = summarize(cross.lam_rel)
    d = sorted([0.1 / 0.55, 0.05 / 0.525, 0.05 / 0.575])
    assert s["n"] == 3
    assert s["median"] == pytest.approx(d[1])
    assert s["p90"] == pytest.approx(float(np.percentile(d, 90)))
    nf = noise_floor(cross, tight_rms=0.05)
    assert nf["all"]["lam"]["n"] == 3
    assert nf["tight"]["lam"]["n"] == 2          # only M-J and M-H have rms ≤ 0.05
    assert nf["by_family_pair"]["marques|nist"]["lam"]["n"] == 1
    assert set(nf["by_source_pair"]) == {"beenet|jarvis_3d", "beenet|bete_net", "bete_net|jarvis_3d"}


def test_summarize_empty_is_explicit():
    s = summarize(pd.Series([], dtype=float))
    assert s["n"] == 0 and math.isnan(s["median"])
