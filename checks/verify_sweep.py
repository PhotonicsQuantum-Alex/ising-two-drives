"""Replay the temperature sweep and both fitted controls with tensor-axis mixers."""
import json
from pathlib import Path
import numpy as np

from experiments.paths import read
from experiments.prepare_benchmark import HS, graphs, rules

from experiments.paths import DATA


from ising_drives.circuit import propagate


def verify():
    rows = read(DATA, "temperature.csv")
    lookup = {(r["graph"],float(r["h"]),r["method"]): r for r in rows}
    assert len(rows) == len(lookup) == 3927
    archived = json.loads((DATA/"graphs.json").read_text())
    worst = np.zeros(2)
    for (name,n,edges), reference in zip(graphs(), archived, strict=True):
        assert reference == dict(graph=name, n=n, edges=[list(e) for e in edges])
        z = 1 - 2*np.indices((2,)*n, dtype=np.int8).reshape(n,-1)
        energy = sum(w*z[i]*z[j] for i,j,w in edges)
        schedules = list(rules(n, edges))
        for h in HS:
            target = np.exp(-h*energy)
            target /= np.linalg.norm(target)
            for name_rule, schedule, coefficient in schedules:
                row = lookup.pop((name,h,name_rule))
                y = propagate(n,energy,schedule(h))
                err = np.linalg.norm(y - target * np.vdot(target, y))**2
                tv = .5*np.sum(abs(abs(y)**2 - target**2))
                diff = np.abs([err-float(row["error"]), tv-float(row["tv"])])
                worst = np.maximum(worst, diff)
                assert max(diff) < 1e-12
                np.testing.assert_allclose(-np.log1p(-err)/(n*h**6), float(row["rate"]),
                                           rtol=1e-6, atol=1e-9)
                if coefficient is not None:
                    np.testing.assert_allclose(coefficient/n, float(row["C6_per_site"]),
                                               rtol=1e-12, atol=1e-12)
    assert not lookup
    print(len(rows), "rows verified. Maximum absolute differences in error and TV", worst)


def verify_fits():
    graphs_by_name = {g["graph"]: g for g in json.loads((DATA/"graphs.json").read_text())
                      if g["n"] <= 8}
    expected = {(g, h, method) for g in graphs_by_name for h in (.04, .10, .20)
                for method in ("fit1", "fit2")}
    worst = np.zeros(2)
    for row in read(DATA, "cost.csv"):
        method = row["method"]
        if method not in ("fit1", "fit2"):
            continue
        name, h = row["graph"], float(row["h"])
        expected.remove((name, h, method))
        graph = graphs_by_name[name]
        n = graph["n"]
        angles = np.array(json.loads(row["angles"]))
        assert angles.size == (2 if method == "fit1" else 4)
        assert np.abs(angles[::2]).sum() <= h*(np.sqrt(11)+np.sqrt(3))+1e-10
        z = 1 - 2*np.indices((2,)*n, dtype=np.int8).reshape(n,-1)
        energy = sum(w*z[i]*z[j] for i,j,w in graph["edges"])
        t = np.exp(-h*energy)
        t /= np.linalg.norm(t)
        y = propagate(n, energy, angles)
        err = np.linalg.norm(y - t * np.vdot(t, y))**2
        tv = .5*np.sum(abs(abs(y)**2 - t**2))
        worst = np.maximum(worst, np.abs([err-float(row["error"]), tv-float(row["tv"])]))
    assert not expected and max(worst) < 1e-12
    print("Fitted schedules verified. Maximum absolute differences in error and TV", worst)


if __name__ == "__main__":
    verify()
    verify_fits()
