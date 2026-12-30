"""Contract tests: run the readers on verbatim excerpts of the real source files (tests/data, see its README)."""
import json
import math

import pytest

from ephdb.derive import KB_MEV_PER_K
from ephdb.ingest import read_beenet, read_bercx_qe, read_bete, read_columns, read_jarvis
from ephdb.schema import PROTOCOL_FIELDS, UNKNOWN, validate_record


def test_jarvis_3d_real_sample(data_dir):
    recs = list(read_jarvis(data_dir / "jarvis_3d_sample.json", "3d"))
    assert [r.source_id for r in recs] == ["JVASP-1014", "JVASP-11981"]
    r = recs[0]
    assert r.source == "jarvis_3d" and r.source_family == "nist"
    assert r.label_origin == "spectrum" and r.has_spectrum and len(r.a2f) == 50
    assert r.lam_table == 0.7572 and r.wlog_table_K == 164.9922  # original file values
    assert r.lam == pytest.approx(0.7572, rel=2e-3)              # spectrum integral agrees with the table value (measured 0.7576)
    assert r.wlog_K == pytest.approx(164.9922, rel=5e-3)
    assert r.dyn_stable == "true" and recs[1].dyn_stable == "false"
    assert r.protocol["functional"] == "PBEsol" and r.protocol["kgrid"] == UNKNOWN
    assert r.license == UNKNOWN and r.label_ok and "data_" in r.cif


def test_jarvis_2d_real_sample(data_dir):
    recs = list(read_jarvis(data_dir / "jarvis_2d_sample.json", "2d"))
    assert len(recs) == 2 and all(r.source == "jarvis_2d" for r in recs)
    assert json.loads(recs[0].extra)["dim"] == "2d"


def test_bete_net_real_sample(data_dir):
    recs = list(read_bete(data_dir / "bete_net_sample.json", data_dir / "bete_net_structures"))
    assert [r.source_id for r in recs] == ["Cs_mp_1", "Y1In1Pd1Au1_mp_1215995", "Y1Sn1Pd2_mp_5538"]
    r = recs[0]
    assert r.source_family == "hennig" and r.has_spectrum
    assert r.lam_table == 0.2004926698
    assert r.wlog_table_K == pytest.approx(2.0044189371 / KB_MEV_PER_K)  # meV -> K
    assert r.lam == pytest.approx(r.lam_table, rel=1e-2)
    assert r.w2_table_K == pytest.approx(math.sqrt(6.2577139186) / KB_MEV_PER_K)
    assert r.dyn_stable == "true" and r.protocol["smearing"] == "0.02Ry"


def test_beenet_real_sample_two_smearings(data_dir):
    recs = list(read_beenet(data_dir / "beenet_sample.json", data_dir / "beenet_structures"))
    assert len(recs) == 4
    by = {(r.source_id, r.protocol_tag): r for r in recs}
    a2, a5 = by[("agm001117008", "sigma2")], by[("agm001117008", "sigma5")]
    assert a2.is_primary and not a5.is_primary
    assert a2.protocol_id != a5.protocol_id                       # different smearing -> different protocol
    assert a2.lam_table == 1.7993222417 and a5.lam_table == 1.5902249929
    assert a2.lam == pytest.approx(a2.lam_table, rel=1e-3) and a5.lam == pytest.approx(a5.lam_table, rel=1e-3)
    assert a2.wlog_K == pytest.approx(9.5348329101 / KB_MEV_PER_K, rel=1e-3)
    assert a2.license == "CC-BY-4.0" and a2.protocol["smearing"] == "series-index-2"


def test_read_columns_matches_json_load(data_dir):
    p = data_dir / "bete_net_sample.json"
    full = json.load(open(p, encoding="utf8"))
    got = read_columns(p, {"comp_name", "lambda", "a2F"})
    assert set(got) == {"comp_name", "lambda", "a2F"}
    for c in got:
        assert got[c] == full[c]


def test_every_record_validates_and_has_no_none(data_dir):
    recs = (list(read_jarvis(data_dir / "jarvis_3d_sample.json")) + list(read_bete(data_dir / "bete_net_sample.json", data_dir / "bete_net_structures"))
            + list(read_beenet(data_dir / "beenet_sample.json", data_dir / "beenet_structures")))
    for r in recs:
        validate_record(r)
        row = r.to_row()
        assert all(row[f"proto_{k}"] not in (None, "") for k in PROTOCOL_FIELDS)
        assert row["license"] and row["license_basis"]


def test_bercx_qe_real_sample_primary_is_finest_q(data_dir):
    recs = list(read_bercx_qe(data_dir / "bercx_qe_sample.jsonl"))
    assert len(recs) == 9 and all(r.source == "bercx_qe" and r.source_family == "bercx" for r in recs)
    ok = {r.source_id: r for r in recs if r.source_id == "icsd-60614"}["icsd-60614"]  # V, q0.5, table value λ=1.2426
    assert ok.lam_table == 1.2426 and ok.wlog_table_K == 228.4681
    assert ok.lam == pytest.approx(1.2426, rel=5e-3) and not ok.table_mismatch
    assert ok.protocol_tag == "q0.5" and ok.is_primary             # the sample has only q0.5 for V
    assert len(json.loads(ok.extra)["lambda_by_sigma"]) == 10
    # entries whose spectrum integral differs from the table by > 5% (systems with unstable modes) must be flagged, not silently used
    bad = [r for r in recs if r.table_mismatch]
    assert {r.source_id for r in bad} >= {"mpds-S1215500", "mpds-S1610160"}
