"""Compare the output of reproduce.sh with the published results/, value by value.

Usage: python compare_results.py out/results        (from the root of the repository; numpy and pandas only)
Exit code 1 if a value differs by more than one part in 10^6 (absolute 10^-6 for values below one).
"""
import json
import sys
from pathlib import Path

import pandas as pd

REF, NEW = Path(__file__).resolve().parent / "results", Path(sys.argv[1])
TOL = 1e-6
# These counts include 2,078 entries without a spectrum from a source that the paper does not use.
SKIP = {"claims.json/n_usable", "claims.json/n_nospec"}


def walk(a, b, p):
    if p in SKIP:
        return
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(a.keys() | b.keys()):
            if k in a and k in b:
                yield from walk(a[k], b[k], f"{p}/{k}")
            else:
                yield f"{p}/{k}", "present" if k in a else "absent", "present" if k in b else "absent"
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            yield from walk(x, y, f"{p}[{i}]")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if not (a == b or abs(a - b) <= TOL * max(1, abs(a)) or (a != a and b != b)):
            yield p, a, b
    elif a != b:
        yield p, a, b


def main():
    bad = 0
    for f in sorted(REF.iterdir()):
        if f.name == "partition_convergence.json":  # checked by check_dfpt.py
            continue
        if f.suffix == ".json":
            d = list(walk(*(json.loads((q / f.name).read_text(encoding="utf-8")) for q in (REF, NEW)), f.name))
        else:
            d = []
            try:
                pd.testing.assert_frame_equal(pd.read_csv(f), pd.read_csv(NEW / f.name), rtol=TOL, atol=TOL)
            except AssertionError as e:
                d = [(f.name, " ".join(str(e).split())[:200], "")]
        bad += len(d)
        print("DIFF" if d else "ok  ", f.name, *d[:5])
    print("differences:", bad)
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
