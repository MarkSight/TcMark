"""The ephdb/v1 schema. Missing items must be written as unknown; an unknown protocol is a class of its own."""
import math

import pytest

from ephdb.schema import (
    PROTOCOL_FIELDS,
    SCHEMA_VERSION,
    UNKNOWN,
    EphRecord,
    protocol_id,
    validate_record,
)


def _good(**kw) -> EphRecord:
    base = dict(
        rec_id="jarvis_3d:JVASP-1:std", source="jarvis_3d", source_family="nist", source_id="JVASP-1",
        protocol_tag="std", cif="data_x", formula="Al", n_sites=1, spacegroup=225,
        protocol={k: UNKNOWN for k in PROTOCOL_FIELDS}, protocol_note="test",
        license=UNKNOWN, license_basis=UNKNOWN,
        lam=0.4, wlog_K=300.0, w2_K=320.0, label_origin="table", has_spectrum=False,
        lam_table=0.4, wlog_table_K=300.0, w2_table_K=320.0,
        a2f_freq_meV=[], a2f=[], dyn_stable=UNKNOWN,
    )
    base.update(kw)
    return EphRecord(**base)


def test_version_string():
    assert SCHEMA_VERSION == "ephdb/v1"


def test_protocol_id_distinguishes_unknown_from_known():
    p_unknown = {k: UNKNOWN for k in PROTOCOL_FIELDS}
    p_pbe = dict(p_unknown, functional="PBE")
    p_pbesol = dict(p_unknown, functional="PBEsol")
    ids = {protocol_id(p_unknown), protocol_id(p_pbe), protocol_id(p_pbesol)}
    assert len(ids) == 3
    assert protocol_id(p_pbe) == protocol_id(dict(reversed(list(p_pbe.items()))))  # independent of key order


def test_protocol_id_rejects_missing_field():
    p = {k: UNKNOWN for k in PROTOCOL_FIELDS}
    del p["kgrid"]
    with pytest.raises(ValueError, match="kgrid"):
        protocol_id(p)


def test_validate_accepts_explicit_unknown():
    validate_record(_good())


@pytest.mark.parametrize("field", ["source", "source_family", "license", "license_basis", "protocol_note"])
def test_validate_rejects_empty_or_none_string_fields(field):
    for bad in ("", None):
        with pytest.raises(ValueError, match=field):
            validate_record(_good(**{field: bad}))


def test_validate_rejects_none_inside_protocol():
    proto = {k: UNKNOWN for k in PROTOCOL_FIELDS}
    proto["smearing"] = None
    with pytest.raises(ValueError, match="smearing"):
        validate_record(_good(protocol=proto))


def test_validate_rejects_unknown_family_and_origin():
    with pytest.raises(ValueError, match="source_family"):
        validate_record(_good(source_family="mystery"))
    with pytest.raises(ValueError, match="label_origin"):
        validate_record(_good(label_origin="guess"))


def test_spectrum_origin_requires_spectrum_and_equal_lengths():
    with pytest.raises(ValueError, match="spectrum"):
        validate_record(_good(label_origin="spectrum", has_spectrum=False))
    with pytest.raises(ValueError, match="lengths differ"):
        validate_record(_good(label_origin="spectrum", has_spectrum=True, a2f_freq_meV=[1.0, 2.0], a2f=[0.1]))


def test_label_ok_requires_finite_positive_lambda_and_wlog():
    assert _good().label_ok is True
    assert _good(lam=0.0).label_ok is False
    assert _good(lam=math.nan).label_ok is False
    assert _good(wlog_K=math.nan).label_ok is False
    assert _good(wlog_K=-1.0).label_ok is False
