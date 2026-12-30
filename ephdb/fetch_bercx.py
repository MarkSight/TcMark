"""Extract electron-phonon results from the `.aiida` archive of Materials Cloud record 0kqen-w8h90 (Bercx et al., arXiv:2503.10943).

Method: db.sqlite3 (about 0.16 GB compressed) is fetched whole; the result files with λ and α²F are small files repo/<hash>,
fetched one by one with the Range reads of `remotezip`, without downloading the whole 8-15 GB archive.
The output is a compact jsonl.gz read by ingest.

Usage:  python -m ephdb.fetch_bercx --raw <raw data directory> [--db PATH] [--out PATH] [--threads N]

By default the database is read from <raw>/bercx_mc/QE-screening.aiida.db.sqlite3 (the db.sqlite3 member of QE-screening.aiida)
and the extract is written to <raw>/bercx_mc/qe_extract.jsonl.gz.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sqlite3
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .remotezip import RemoteZip, open_http

BASE = "https://archive.materialscloud.org/api/records/0kqen-w8h90/files/%s/content"
QE_GROUPS = {2: "q0.7", 1: "q0.5", 4: "q0.3"}  # AiiDA group id -> q-point distance (Å⁻¹)

_LAMBDA_RE = re.compile(r"Broadening\s+([\d.]+)\s+lambda\s+([\d.Ee+-]+)\s+dos\(Ef\)\s+([\d.Ee+-]+)\s+omega_ln \[K\]\s+([\d.Ee+-]+)")


def parse_lambda_file(text: str) -> list[dict]:
    """QE `lambda` file: one line per smearing (Ry, λ, dos(Ef), ω_ln[K])."""
    return [
        {"sigma_Ry": float(a), "lam": float(b), "dos_ef": float(c), "wlog_K": float(d)}
        for a, b, c, d in _LAMBDA_RE.findall(text)
    ]


def parse_a2f_dos(text: str) -> tuple[list[float], list[float]]:
    """QE `a2F.dosN`: column 1 is the frequency (Ry), column 2 the total α²F; only points with ω>0 are kept."""
    f, a = [], []
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        p = line.split()
        try:
            w = float(p[0])
        except ValueError:  # the "lambda = ..." summary line at the end of the file is not spectrum data
            continue
        if w > 0:
            f.append(w)
            a.append(float(p[1]))
    return f, a


def _key(k: str) -> str:
    return f"repo/{k}"


def _wc_rows(con: sqlite3.Connection, group_id: int):
    q = (
        "select n.id, n.extras from db_dbnode n join db_dbgroup_dbnodes gn on gn.dbnode_id=n.id "
        "where gn.dbgroup_id=? and n.process_type like '%electronphonon%'"
    )
    return con.execute(q, (group_id,)).fetchall()


def _structure_of(con, wc_id):
    r = con.execute(
        "select n.attributes from db_dblink l join db_dbnode n on n.id=l.input_id where l.output_id=? and l.label='structure'",
        (wc_id,),
    ).fetchone()
    a = json.loads(r[0])
    kinds = {k["name"]: k["symbols"][0] for k in a["kinds"]}
    return {
        "cell": a["cell"],
        "species": [kinds[s["kind_name"]] for s in a["sites"]],
        "cart": [s["position"] for s in a["sites"]],
    }


def _retrieved_meta(con, wc_id):
    r = con.execute(
        "select n.repository_metadata from db_dblink l join db_dbnode n on n.id=l.output_id where l.input_id=? and l.label='retrieved' and l.type='return'",
        (wc_id,),
    ).fetchone()
    return json.loads(r[0]).get("o", {}) if r else {}


def fetch_qe(db: Path, out: Path, threads: int = 12, rz: RemoteZip | None = None, limit_per_group: int | None = None) -> int:
    con = sqlite3.connect(db)
    rz = rz or open_http(BASE % "QE-screening.aiida")
    jobs = []
    for gid, qname in QE_GROUPS.items():
        for wc_id, extras in _wc_rows(con, gid)[:limit_per_group]:
            meta = _retrieved_meta(con, wc_id)
            jobs.append((qname, wc_id, json.loads(extras), meta, _structure_of(con, wc_id)))

    def work(job):
        qname, wc_id, ex, meta, struct = job
        rec = {"q": qname, "wc_id": wc_id, "source_db": ex.get("source_db"), "source_id": ex.get("source_id"),
               "formula": ex.get("formula_hill"), "n_sites": ex.get("number_of_sites")}
        if "lambda" not in meta:
            rec["status"] = "no_lambda_file"
            return rec
        try:
            rec["lambda_rows"] = parse_lambda_file(rz.read(_key(meta["lambda"]["k"])).decode())
            if "a2F.dos1" in meta:
                f, a = parse_a2f_dos(rz.read(_key(meta["a2F.dos1"]["k"])).decode())
                rec["a2f_freq_Ry"], rec["a2f"] = f, a
            rec["structure"] = struct
            rec["status"] = "ok"
        except Exception as e:  # noqa: BLE001 - record the reason of a single failure and continue
            rec["status"] = f"error: {e}"
        return rec

    n_ok = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt", encoding="utf8", newline="\n") as fh, ThreadPoolExecutor(threads) as ex:
        for i, rec in enumerate(ex.map(work, jobs)):
            fh.write(json.dumps(rec) + "\n")
            n_ok += rec.get("status") == "ok"
            if i % 500 == 0:
                print(f"qe {i}/{len(jobs)} ok={n_ok}", file=sys.stderr, flush=True)
    return n_ok


def main(argv=None):
    ap = argparse.ArgumentParser(description="Extract the QE screening results of Materials Cloud record 0kqen-w8h90.")
    ap.add_argument("--raw", type=Path, required=True, help="raw data directory; files are under <raw>/bercx_mc/")
    ap.add_argument("--db", type=Path, help="path to the archive database")
    ap.add_argument("--out", type=Path, help="path of the output jsonl.gz")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None, help="take only the first N per group (for making samples)")
    a = ap.parse_args(argv)
    d = a.raw / "bercx_mc"
    n = fetch_qe(a.db or d / "QE-screening.aiida.db.sqlite3", a.out or d / "qe_extract.jsonl.gz", a.threads, limit_per_group=a.limit)
    print("ok records:", n)


if __name__ == "__main__":
    main()
