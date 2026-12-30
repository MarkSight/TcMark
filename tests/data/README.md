# Sample data for the contract tests

Verbatim excerpts of the real source files (rows or columns removed, no values changed).

| File | Source | Excerpt |
|---|---|---|
| jarvis_3d_sample.json | figshare 21370572 `jarvis_epc_data_figshare_1058.json` | entries 1 and 2 (the second is unstable) |
| jarvis_2d_sample.json | same project, `jarvis_epc_data_2d.json` | first 2 entries |
| bete_net_sample.json, bete_net_structures/ | GitHub henniggroup/BETE-NET `database.json` | first 3 rows; only the columns used by the reader |
| beenet_sample.json, beenet_structures/ | Hugging Face paprakash/BEE-NET_data `database.json` | first 2 rows; large phonon density-of-states columns removed |
| bercx_qe_sample.jsonl | Materials Cloud 0kqen-w8h90 `QE-screening.aiida`, extracted by `ephdb.fetch_bercx --limit 3` | first 3 workchains of each q group (9 in total); parsed `lambda` and `a2F.dos1` with the structure, not the archive files themselves |
