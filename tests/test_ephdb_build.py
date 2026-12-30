"""End-to-end build on real samples (small samples, counts checked by hand)."""
import gzip
import shutil

import pandas as pd

from ephdb.build import Sources, build, main


def test_build_on_real_samples(data_dir, tmp_path):
    src = Sources(
        jarvis_3d=data_dir / "jarvis_3d_sample.json", jarvis_2d=data_dir / "jarvis_2d_sample.json",
        bete_db=data_dir / "bete_net_sample.json", bete_structs=data_dir / "bete_net_structures",
        beenet_db=data_dir / "beenet_sample.json", beenet_structs=data_dir / "beenet_structures",
        bercx_qe=data_dir / "bercx_qe_sample.jsonl",
    )
    st = build(src, tmp_path)
    df = pd.read_parquet(tmp_path / "ephdb_v1.parquet")
    # 2+2+3 + BEE-NET 2 rows x 2 smearings + QE 9
    assert len(df) == 2 + 2 + 3 + 4 + 9
    assert st["n_records"] == len(df)
    assert df.rec_id.is_unique
    assert df.struct_uid.notna().all() and (df.license != "").all()
    assert set(df.source) == {"jarvis_3d", "jarvis_2d", "bete_net", "beenet_hf", "bercx_qe"}
    assert (tmp_path / "pairs_v1.parquet").exists() and (tmp_path / "build_stats.json").exists()


def test_command_line_reads_the_documented_raw_layout(data_dir, tmp_path, capsys):
    raw, out = tmp_path / "raw", tmp_path / "out"
    for src, dst in (("jarvis_3d_sample.json", "jarvis_figshare/jarvis_epc_data_figshare_1058.json"),
                     ("jarvis_2d_sample.json", "jarvis_figshare/jarvis_epc_data_2d.json"),
                     ("bete_net_sample.json", "bete_net/database.json"), ("beenet_sample.json", "beenet_hf/database.json")):
        (raw / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(data_dir / src, raw / dst)
    shutil.copytree(data_dir / "bete_net_structures", raw / "bete_net/structures")
    shutil.copytree(data_dir / "beenet_structures", raw / "beenet_hf/structures")
    (raw / "bercx_mc").mkdir()
    (raw / "bercx_mc/qe_extract.jsonl.gz").write_bytes(gzip.compress((data_dir / "bercx_qe_sample.jsonl").read_bytes()))
    main(["--raw", str(raw), "--out", str(out)])
    assert '"n_records": 20' in capsys.readouterr().out
    assert (out / "ephdb_v1.parquet").exists()
