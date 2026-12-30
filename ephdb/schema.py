"""The ephdb/v1 record schema. Missing items are written explicitly as unknown."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field

SCHEMA_VERSION = "ephdb/v1"
UNKNOWN = "unknown"
PROTOCOL_FIELDS = ("functional", "pseudo", "code", "kgrid", "qgrid", "smearing", "soc", "ecut", "method", "pressure_gpa")
FAMILIES = ("nist", "hennig", "marques", "bercx")
LABEL_ORIGINS = ("spectrum", "table")
_STR_FIELDS = ("rec_id", "source", "source_family", "source_id", "protocol_tag", "formula", "protocol_note", "license", "license_basis", "dyn_stable")


def protocol_id(protocol: dict) -> str:
    """Hash of the protocol fields. A missing field is an error; unknown takes part like any value (an unknown protocol is a class of its own)."""
    for k in PROTOCOL_FIELDS:
        if k not in protocol:
            raise ValueError(f"protocol is missing field {k}")
    s = json.dumps({k: protocol[k] for k in PROTOCOL_FIELDS}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(s.encode()).hexdigest()[:12]


@dataclass
class EphRecord:
    rec_id: str
    source: str
    source_family: str
    source_id: str
    protocol_tag: str
    cif: str
    formula: str
    n_sites: int
    spacegroup: int
    protocol: dict
    protocol_note: str
    license: str
    license_basis: str
    lam: float
    wlog_K: float
    w2_K: float
    label_origin: str
    has_spectrum: bool
    lam_table: float
    wlog_table_K: float
    w2_table_K: float
    a2f_freq_meV: list
    a2f: list
    dyn_stable: str
    fidelity: str = UNKNOWN
    acq: str = "public"
    split_tags: str = '{"family": "unknown", "date": "unknown"}'
    extra: str = "{}"
    is_primary: bool = True
    table_mismatch: bool = False
    schema: str = field(default=SCHEMA_VERSION)

    @property
    def label_ok(self) -> bool:
        return all(isinstance(x, (int, float)) and math.isfinite(x) and x > 0 for x in (self.lam, self.wlog_K))

    @property
    def protocol_id(self) -> str:
        return protocol_id(self.protocol)

    def to_row(self) -> dict:
        d = asdict(self)
        proto = d.pop("protocol")
        d.update({f"proto_{k}": v for k, v in proto.items()})
        d["protocol_id"] = self.protocol_id
        d["label_ok"] = self.label_ok
        return d


def validate_record(r: EphRecord) -> None:
    for f in _STR_FIELDS:
        v = getattr(r, f)
        if not isinstance(v, str) or not v.strip():
            raise ValueError(f"{f} must not be empty or None (write unknown if missing)")
    for k in PROTOCOL_FIELDS:
        v = r.protocol.get(k)
        if not isinstance(v, str) or not v.strip():
            raise ValueError(f"protocol field {k} must not be empty or None")
    if r.source_family not in FAMILIES:
        raise ValueError(f"invalid source_family: {r.source_family}")
    if r.label_origin not in LABEL_ORIGINS:
        raise ValueError(f"invalid label_origin: {r.label_origin}")
    if r.label_origin == "spectrum" and not r.has_spectrum:
        raise ValueError("label_origin=spectrum but has_spectrum is false (no spectrum)")
    if r.has_spectrum and len(r.a2f_freq_meV) != len(r.a2f):
        raise ValueError("a2f and frequency lengths differ")
