"""Published structure identifiers are adopted unless entries are missing or distinct structures were merged."""
import pandas as pd
import pytest

from ephdb.build import adopt_ids


def write(d, ids):
    pd.DataFrame({"entry": ["a", "a", "b", "c"], "struct_uid": ["s2", "s2", "s2", "s1"], "lam": [1.0, 2.0, 3.0, 4.0]}).to_parquet(d / "ephdb_v1.parquet")
    pd.DataFrame({"struct_uid": ["s1", "s2"], "rec_a": ["c", "a"]}).to_parquet(d / "pairs_v1.parquet")
    pd.DataFrame(ids, columns=["entry", "struct_uid"]).to_parquet(d / "ids.parquet")
    return d, d / "ids.parquet"


def test_equal_division_adopts_the_published_identifiers(tmp_path):
    adopt_ids(*write(tmp_path, [("c", "z"), ("a", "y"), ("b", "y")]))
    t = pd.read_parquet(tmp_path / "ephdb_v1.parquet")
    assert t.struct_uid.tolist() == ["y", "y", "y", "z"] and t.lam.tolist() == [1, 2, 3, 4]
    assert pd.read_parquet(tmp_path / "pairs_v1.parquet").rec_a.tolist() == ["a", "c"]


def test_a_published_group_may_join_several_rebuilt_ones(tmp_path):
    adopt_ids(*write(tmp_path, [("a", "y"), ("b", "y"), ("c", "y")]))
    assert pd.read_parquet(tmp_path / "ephdb_v1.parquet").struct_uid.tolist() == ["y"] * 4


@pytest.mark.parametrize("ids", [[("a", "y"), ("b", "x"), ("c", "z")], [("a", "y"), ("b", "y")]])
def test_merged_structures_or_missing_entries_stop_the_program(tmp_path, ids):
    with pytest.raises(ValueError):
        adopt_ids(*write(tmp_path, ids))
