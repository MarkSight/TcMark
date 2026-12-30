"""Streaming build of the whole library: read the sources -> write parquet in batches -> cluster by structure matching -> write back struct_uid -> pair differences and noise floor.

Usage:  python -m ephdb.build --raw <raw data directory> --out <output directory> [--ids inputs/entries.parquet]

Files required under the raw data directory (see Sources.default):
    jarvis_figshare/jarvis_epc_data_figshare_1058.json
    jarvis_figshare/jarvis_epc_data_2d.json
    bete_net/database.json
    bete_net/structures/<row>.cif
    beenet_hf/database.json
    beenet_hf/structures/<index>.cif
    bercx_mc/qe_extract.jsonl.gz          (produced by ephdb.fetch_bercx)

Public addresses of the sources:
    BEE-NET   Hugging Face dataset paprakash/BEE-NET_data; source data: Materials Cloud record 3kbt5-r3n56
    BETE-NET  https://github.com/henniggroup/BETE-NET
    Bercx     Materials Cloud record 0kqen-w8h90 (extract with ephdb.fetch_bercx)
    JARVIS    figshare 21370572 (3D) and the 2D set of the same project

Memory: records are written in batches of 500 rows; only the needed columns of the BEE-NET database.json are built (about 0.2 GB of objects);
clustering loads only the primitive structure of each entry (about 10,000 small structures). Estimated peak below 1.5 GB.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import ingest
from .dedup import cluster_entries, noise_floor, pair_table
from .ingest import structure_from_cif_text

BATCH = 500


@dataclass
class Sources:
    jarvis_3d: Path | None = None
    jarvis_2d: Path | None = None
    bete_db: Path | None = None
    bete_structs: Path | None = None
    beenet_db: Path | None = None
    beenet_structs: Path | None = None
    bercx_qe: Path | None = None

    @classmethod
    def default(cls, raw: Path) -> "Sources":
        return cls(
            jarvis_3d=raw / "jarvis_figshare/jarvis_epc_data_figshare_1058.json", jarvis_2d=raw / "jarvis_figshare/jarvis_epc_data_2d.json",
            bete_db=raw / "bete_net/database.json", bete_structs=raw / "bete_net/structures",
            beenet_db=raw / "beenet_hf/database.json", beenet_structs=raw / "beenet_hf/structures",
            bercx_qe=raw / "bercx_mc/qe_extract.jsonl.gz",
        )


def iter_records(src: Sources, stats: dict):
    if src.jarvis_3d:
        yield from ingest.read_jarvis(src.jarvis_3d, "3d")
    if src.jarvis_2d:
        yield from ingest.read_jarvis(src.jarvis_2d, "2d")
    if src.bete_db:
        yield from ingest.read_bete(src.bete_db, src.bete_structs)
    if src.beenet_db:
        yield from ingest.read_beenet(src.beenet_db, src.beenet_structs)
    if src.bercx_qe:
        yield from ingest.read_bercx_qe(src.bercx_qe)


def build(src: Sources, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    stats: dict = {}
    tmp = out / "records.tmp.parquet"
    writer, batch, schema = None, [], None

    def flush():
        nonlocal writer, batch
        if batch:
            nonlocal schema
            if schema is None:  # fixed after inferring from the first batch: empty lists would be inferred as null type, so spectrum columns are set to list<double>
                inferred = pa.Table.from_pylist(batch).schema
                schema = pa.schema([pa.field(f.name, pa.list_(pa.float64())) if f.name in ("a2f_freq_meV", "a2f") else f for f in inferred])
            t = pa.Table.from_pylist(batch, schema=schema)
            writer = writer or pq.ParquetWriter(tmp, schema)
            writer.write_table(t)
            batch = []

    for r in iter_records(src, stats):
        row = r.to_row()
        row["entry"] = f"{r.source}:{r.source_id}"
        batch.append(row)
        if len(batch) >= BATCH:
            flush()
    flush()
    writer.close()

    # clustering: one structure per entry (shared by the protocols of that entry)
    cols = pd.read_parquet(tmp, columns=["entry", "cif"]).drop_duplicates("entry")
    entries = {e: structure_from_cif_text(c) for e, c in zip(cols.entry, cols.cif)}
    uid, pairs = cluster_entries(entries)
    rms = {frozenset((a, b)): d for a, b, d in pairs}
    del entries

    # write back struct_uid (row group by row group)
    final = out / "ephdb_v1.parquet"
    pf = pq.ParquetFile(tmp)
    w = None
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i)
        ents = t.column("entry").to_pylist()
        t = t.append_column("struct_uid", pa.array([uid[e] for e in ents]))
        w = w or pq.ParquetWriter(final, t.schema)
        w.write_table(t)
    w.close()
    pf.close()
    tmp.unlink()

    keep = ["rec_id", "entry", "struct_uid", "source", "source_family", "is_primary", "lam", "wlog_K", "w2_K", "label_ok", "table_mismatch", "has_spectrum", "label_origin", "protocol_tag"]
    df = pd.read_parquet(final, columns=keep)
    cross, intra = pair_table(df, rms)
    cross.to_parquet(out / "pairs_v1.parquet")
    intra.to_parquet(out / "pairs_intra_v1.parquet")
    clean = df[~df.table_mismatch]
    cross_clean, _ = pair_table(clean, rms)
    stats.update(
        n_records=len(df), n_label_ok=int(df.label_ok.sum()), n_with_spectrum=int(df.has_spectrum.sum()),
        n_entries=int(df.entry.nunique()), n_structures=int(df.struct_uid.nunique()),
        n_label_ok_primary_entries=int(df[df.label_ok & df.is_primary].entry.nunique()),
        n_mismatch=int(df.table_mismatch.sum()),
        by_source=df.groupby("source").agg(records=("rec_id", "size"), entries=("entry", "nunique"), spectrum=("has_spectrum", "sum"), label_ok=("label_ok", "sum")).astype(int).to_dict("index"),
        noise_floor=noise_floor(cross), noise_floor_excluding_table_mismatch=noise_floor(cross_clean),
        intra_family=noise_floor(intra.assign(rms_dist=0.0)) if len(intra) else {},
    )
    (out / "build_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1, default=lambda x: None if isinstance(x, float) and math.isnan(x) else x), encoding="utf8", newline="\n")
    return stats


def adopt_ids(out: Path, ids: Path) -> None:
    """Replace the structure identifiers by the published ones; stop if the entries differ or if structures that are distinct in the paper were merged.

    The paper determined the duplicates together with two further sets of calculations that it does not use otherwise. An entry of these sets
    can connect two entries that do not match each other directly (one case, elemental In), so a published group may consist of several rebuilt ones.
    """
    want = pd.read_parquet(ids).set_index("entry").struct_uid
    lib, pairs = out / "ephdb_v1.parquet", out / "pairs_v1.parquet"
    got = pd.read_parquet(lib, columns=["entry", "struct_uid"]).drop_duplicates("entry").set_index("entry").struct_uid
    if set(got.index) != set(want.index):
        raise ValueError(f"{len(set(got.index) ^ set(want.index))} entries differ from the published set")
    m = pd.DataFrame({"got": got, "want": want.reindex(got.index)}).drop_duplicates()
    if m.got.duplicated().any():
        raise ValueError("structures that are distinct in the published set were merged")
    print("published groups that consist of several rebuilt ones:", int(m.want[m.want.duplicated()].nunique()))
    m = m.set_index("got").want
    t = pq.read_table(lib)
    i = t.schema.get_field_index("struct_uid")
    pq.write_table(t.set_column(i, "struct_uid", pa.array(m.loc[t.column(i).to_pylist()].tolist())), lib)
    q = pd.read_parquet(pairs)
    q.assign(struct_uid=q.struct_uid.map(m)).sort_values("struct_uid", kind="stable").reset_index(drop=True).to_parquet(pairs)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build the electron-phonon library from the raw source files.")
    ap.add_argument("--raw", type=Path, required=True, help="raw data directory (layout: see the module docstring)")
    ap.add_argument("--out", type=Path, required=True, help="output directory")
    ap.add_argument("--ids", type=Path, help="table with the published structure identifiers (columns entry, struct_uid)")
    a = ap.parse_args(argv)
    stats = build(Sources.default(a.raw), a.out)
    if a.ids:
        adopt_ids(a.out, a.ids)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
