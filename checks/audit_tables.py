"""Reproduce the finite-h table and check noise/witness claims from archived rows.

Uses only the standard library. Optionally pass a regenerated data directory.
No simulation, fitting or file writes are performed.
"""
from collections import defaultdict
from experiments.paths import DATA, read
import json
from math import isclose, tanh
from pathlib import Path
from statistics import median, quantiles
import sys


def summary(rows, key):
    lo, mid, hi = quantiles([float(r[key]) for r in rows], n=4, method="inclusive")
    return f"{mid:.2e} [{lo:.2e}, {hi:.2e}]"


def finite_h(folder):
    graphs = json.loads((folder / "graphs.json").read_text())
    small = {g["graph"]: g for g in graphs if g["n"] <= 8}
    assert len(graphs) == 51 and len(small) == 42
    assert len({tuple(map(tuple, g["edges"])) for g in small.values()}) == 42
    temp = read(folder, "temperature.csv")
    reference = {(r["graph"], float(r["h"]), r["method"]): r for r in temp}
    assert len(reference) == len(temp) == 51 * 11 * 7
    costs = read(folder, "cost.csv")
    methods = ("idle", "prob", "coh", "two", "adaptive", "fit1", "fit2")
    fit1_reference = {.04: (40, "4.06e-05"), .10: (39, "1.51e-03"), .20: (22, "2.14e-02")}
    print("h rule infidelity [Q1,Q3] TV [Q1,Q3] median(ZZ,depth,drive,mixer)")
    for h in (.04, .10, .20):
        data = {}
        for method in methods:
            rows = [r for r in costs if float(r["h"]) == h and r["method"] == method]
            data[method] = {r["graph"]: r for r in rows}
            assert len(rows) == len(small) and data[method].keys() == small.keys()
            for r in rows:
                assert float(r["drive"]) <= float(r["budget"]) + 1e-10
                assert int(r["zz"]) == int(r["drives"]) * len(small[r["graph"]]["edges"])
                # In temperature.csv 'adaptive' has no drive cap.
                if method not in ("adaptive", "fit1", "fit2"):
                    ref = reference[r["graph"], h, method]
                    for key in ("error", "tv"):
                        assert isclose(float(r[key]), float(ref[key]), abs_tol=1e-13)
            resources = [median(float(r[k]) for r in rows)
                         for k in ("zz", "depth", "drive", "mixer")]
            print(f"{h:.2f}", method, summary(rows, "error"), summary(rows, "tv"),
                  *(f"{v:.4f}" for v in resources))
        wins = [sum(float(data["two"][g][key]) < float(data["coh"][g][key])
                    for g in small) for key in ("error", "tv")]
        assert wins == ([25, 38] if h == .20 else [42, 42])
        print("two vs coh wins (infidelity, TV)", wins)
        fit_wins = sum(float(data["two"][g]["error"]) < float(data["fit1"][g]["error"])
                       for g in small)
        fitted = median(float(r["error"]) for r in data["fit1"].values())
        assert (fit_wins, f"{fitted:.2e}") == fit1_reference[h]
        print("two vs fit1 wins (infidelity)", fit_wins)


def noise(folder):
    controls = read(folder, "controls.csv")
    channels = read(folder, "channels.csv")
    assert (len(controls), len(channels)) == (20817, 216)
    pooled, gaps = defaultdict(list), {}
    for row in controls:
        g, h = row["graph"], float(row["h"])
        exact, bound = float(row["gap"]), float(row["bound_gap"])
        degree = 3 if g == "star" else 2
        assert isclose(bound, 1 - degree * tanh(2 * h), abs_tol=1e-12)
        assert exact > 0 and exact >= bound - 1e-12
        assert gaps.setdefault((g, h), (exact, bound)) == (exact, bound)
        if h == .15:
            pooled[row["model"]].append(float(row["error"]))
    assert len(gaps) == 27 and len(pooled["ideal"]) == 3
    ideal = median(pooled["ideal"])
    print(f"h=0.15 ideal median {ideal:.9g}")
    for model in ("drive", "mixer", "spatial", "coupling", "scaled"):
        assert len(pooled[model]) == 384
        value = median(pooled[model])
        shift = value / ideal - 1
        print(f"{model} pooled median {value:.9g} shift {shift:+.4%}")
        assert abs(shift - (.4 if model == "scaled" else 0)) < .02

    for g in ("P6", "star"):
        for p in (1e-4, 1e-3):
            errors = {r["method"]: float(r["error"]) for r in channels
                      if r["graph"] == g and float(r["h"]) == .15
                      and float(r["depol"]) == p and float(r["phase_flip"]) == 0}
            print(g, "p", p, "q=0", errors)
            assert (errors["two"] < errors["coh"]) == (p == 1e-4)

    # 'certificate' uses the conservative bound. Independently check the
    # exact-gap witness by joining each row to the matching finite system.
    for name, rows in (("controls", controls), ("channels", channels)):
        missing = 0
        for row in rows:
            key = row["graph"], float(row["h"])
            exact, bound = gaps[key]
            mu, loss = float(row["energy"]), float(row["error"])
            assert loss <= mu / exact + 1e-12
            if bound > 0:
                assert isclose(float(row["certificate"]), mu / bound, abs_tol=1e-12)
            else:
                assert key == ("star", .20) and row["certificate"] == ""
                missing += 1
        print(name, len(rows), "exact-gap checks,", missing, "blank certificates")


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA
    finite_h(path)
    noise(path)
