"""Deduplication by structure matching, and label differences across sources (noise floor).

Memory strategy: entries are bucketed by "reduced formula|number of atoms in the primitive cell" and matched pairwise within a bucket only.
"""

from __future__ import annotations

import hashlib
import itertools
import math
from collections import defaultdict

import numpy as np
import pandas as pd
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure

LABELS = {"lam": "lam", "wlog": "wlog_K", "w2": "w2_K"}


def make_matcher() -> StructureMatcher:
    return StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5, primitive_cell=True, scale=True)


def _prim(s: Structure) -> Structure:
    return s.get_primitive_structure()


def reduced_key(s: Structure) -> str:
    p = _prim(s)
    return f"{p.composition.reduced_formula}|{len(p)}"


def cluster_entries(entries: dict, matcher: StructureMatcher | None = None):
    """entries: name→Structure. Returns (name→cluster id, [(a, b, rms_dist)]); pairs holds only directly matched pairs."""
    matcher = matcher or make_matcher()
    buckets: dict[str, list[str]] = defaultdict(list)
    prims = {}
    for name in sorted(entries):
        prims[name] = _prim(entries[name])
        p = prims[name]
        buckets[f"{p.composition.reduced_formula}|{len(p)}"].append(name)
    parent = {n: n for n in entries}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    pairs = []
    for names in buckets.values():
        for a, b in itertools.combinations(names, 2):
            if matcher.fit(prims[a], prims[b]):
                d = matcher.get_rms_dist(prims[a], prims[b])
                pairs.append((a, b, float(d[0]) if d else math.nan))
                parent[find(a)] = find(b)
    groups: dict[str, list[str]] = defaultdict(list)
    for n in entries:
        groups[find(n)].append(n)
    uid = {}
    for members in groups.values():
        u = "s" + hashlib.sha1("|".join(sorted(members)).encode()).hexdigest()[:12]
        for m in members:
            uid[m] = u
    return uid, pairs


def rel_diff(a: float, b: float) -> float:
    m = (a + b) / 2.0
    return abs(a - b) / m if m else math.nan


def _pair_rows(a, b, rms):
    row = {"struct_uid": a.struct_uid, "rec_a": a.rec_id, "rec_b": b.rec_id, "source_a": a.source, "source_b": b.source,
           "family_pair": "|".join(sorted((a.source_family, b.source_family))),
           "source_pair": "|".join(sorted((a.source, b.source))), "rms_dist": rms}
    for k, col in LABELS.items():
        x, y = float(getattr(a, col)), float(getattr(b, col))
        ok = math.isfinite(x) and math.isfinite(y) and x > 0 and y > 0
        row[f"{k}_rel"] = rel_diff(x, y) if ok else math.nan
        row[f"{k}_ln"] = math.log(x / y) if ok else math.nan
    return row


def pair_table(recs: pd.DataFrame, rms: dict, primary_col: str = "is_primary"):
    """Return (cross-family pairs, same-family pairs with different protocols).

    Cross-family: both records use the primary protocol, are label_ok, belong to different families and to the same cluster;
    rms is the matching displacement stored under the frozenset of the entry pair (NaN if absent).
    Same-family: records of the same entry and family with different protocols, paired two by two.
    """
    recs = recs.reset_index(drop=True)
    cross, intra = [], []
    for _, grp in recs.groupby("struct_uid"):
        rows = list(grp.itertuples(index=False))
        for a, b in itertools.combinations(rows, 2):
            if not (a.label_ok and b.label_ok):
                continue
            if a.source_family != b.source_family:
                if getattr(a, primary_col) and getattr(b, primary_col):
                    cross.append(_pair_rows(a, b, rms.get(frozenset((a.entry, b.entry)), math.nan)))
            elif a.entry == b.entry:
                intra.append(_pair_rows(a, b, 0.0))
    return pd.DataFrame(cross), pd.DataFrame(intra)


def summarize(x: pd.Series) -> dict:
    v = pd.Series(x, dtype=float).dropna().to_numpy()
    if v.size == 0:
        return {"n": 0, "median": math.nan, "p75": math.nan, "p90": math.nan, "p95": math.nan, "mean": math.nan}
    p = np.percentile(v, [50, 75, 90, 95])
    return {"n": int(v.size), "median": float(p[0]), "p75": float(p[1]), "p90": float(p[2]), "p95": float(p[3]), "mean": float(v.mean())}


def _block(df: pd.DataFrame) -> dict:
    return {k: summarize(df[f"{k}_rel"]) for k in LABELS}


def noise_floor(cross: pd.DataFrame, tight_rms: float = 0.05) -> dict:
    if cross.empty:
        return {"all": {}, "tight": {}, "by_family_pair": {}, "by_source_pair": {}}
    tight = cross[cross.rms_dist <= tight_rms]
    return {
        "all": _block(cross),
        "tight": _block(tight),
        "by_family_pair": {k: _block(g) for k, g in cross.groupby("family_pair")},
        "by_source_pair": {k: _block(g) for k, g in cross.groupby("source_pair")},
    }
