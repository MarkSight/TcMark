"""Recompute Table 2 and the convergence tests of Appendix A from the matrices in dfpt/ and compare them with results/.

Usage: python check_dfpt.py        (from the root of the repository; numpy only)
Exit code 1 if any value differs from the published one.
"""
import json
import sys
from pathlib import Path

from epmech.partcheck import check

ROOT = Path(__file__).resolve().parent
TOL = 1.5e-3  # the stored values are rounded to three decimals


def close(a, b):
    if isinstance(a, list):
        return len(a) == len(b) and all(map(close, a, b))
    return a == b if isinstance(a, str) else abs(a - b) <= TOL * max(1, abs(b))


def main():
    ref = [json.loads((ROOT / "results" / n).read_text(encoding="utf-8")) for n in ("partition_check.json", "partition_convergence.json")]
    # name in results/ -> directory, broadening index, q points (None: all)
    jobs = [(ref[0], m, m, 4, None) for m in ref[0]]
    jobs += [(ref[1], f"{m}/isig{s}", d, s, None) for m, d in (("NbC_q3", "NbC_3x3x3"), ("NbC_q4", "NbC"), ("MgB2", "MgB2")) for s in (3, 4, 5, 6)]
    jobs += [(ref[1], m, d, 4, [1, 2, 3]) for m, d in (("MgB2_k16_q1-3", "MgB2"), ("MgB2_k12_q1-3", "MgB2_response_12x12x9"))]
    assert {j[1] for j in jobs} == set(ref[0]) | set(ref[1])
    bad = 0
    for want, name, d, s, q in jobs:
        got = check(ROOT / "dfpt" / d, isig=s, qs=q)
        diff = [k for k in want[name] if not close(got[k], want[name][k])]
        bad += bool(diff)
        print("DIFF" if diff else "ok  ", name, *(f"{k}: {got[k]} / {want[name][k]}" for k in diff or ("elements", "W_exact", "lam_exact")))
    print("differences:", bad)
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
