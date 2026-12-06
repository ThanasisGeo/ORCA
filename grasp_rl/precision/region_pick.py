"""FALLBACK 1A (overnight plan, D17): pick a shifted placement region from the wide sweep.

    python precision/region_pick.py out/sweep_wide.csv <limit_deg>

Candidates: centre shifted by up to +-15 mm in x and y (2.5 mm grid), box half-width kept at 5 mm (D8);
yaw window centre 30-60 deg (2.5 deg grid), half-width 10, 7.5 or 5 deg. Score = Wilson 95% lower bound of
the fraction of sweep placements inside the window covered at <= limit (n >= 30 required), so small windows
do not win on noise. Prints the top 10; the pick is validated on 1,000 fresh placements separately.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from placement import REGION, wilson  # noqa: E402


def main():
    rows = list(csv.DictReader(open(sys.argv[1])))
    lim = float(sys.argv[2])
    dx = np.array([float(r["dx_mm"]) for r in rows])
    dy = np.array([float(r["dy_mm"]) for r in rows])
    yaw = 45.0 + np.array([float(r["dyaw_deg"]) for r in rows])
    cov = np.array([float(r["min_limit_deg"]) <= lim for r in rows])
    print(f"sweep: {len(rows)} placements; covered at <= {lim:g} deg overall {cov.mean():.1%}")
    res = []
    for sx in np.arange(-15, 15.01, 2.5):
        for sy in np.arange(-15, 15.01, 2.5):
            box = (np.abs(dx - sx) <= 5) & (np.abs(dy - sy) <= 5)
            for yc in np.arange(30, 60.01, 2.5):
                for hw in (10.0, 7.5, 5.0):
                    sel = box & (np.abs(yaw - yc) <= hw)
                    n = int(sel.sum())
                    if n < 30:
                        continue
                    k = int(cov[sel].sum())
                    lo, hi = wilson(k, n)
                    res.append((lo, k / n, n, sx, sy, yc, hw))
    res.sort(key=lambda r: (-r[0], -r[6]))
    for lo, p, n, sx, sy, yc, hw in res[:10]:
        print(f"  shift ({sx:+.1f}, {sy:+.1f}) mm, yaw {yc:.1f} +- {hw:.1f}: {p:.1%} (n {n}, lower bound {lo:.1%})")
    lo, p, n, sx, sy, yc, hw = res[0]
    region = dict(cx=round(REGION["cx"] + sx / 1000, 4), cy=round(REGION["cy"] + sy / 1000, 4), dxy=0.005,
                  yaw_deg=float(yc), dyaw_deg=float(hw))
    print("PICK " + json.dumps(region))


if __name__ == "__main__":
    main()
