"""Compare a fresh replay with the archived data and check the fitted TV claims."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from math import isclose

from experiments.paths import read
from experiments.budget import DATA


def compare(directory):
    for name in ('one_box', 'controls', 'channels', 'parent', 'scale'):
        a, b = [read(folder, name+'.csv') for folder in (DATA, directory)]
        assert len(a) == len(b) and a
        for x, y in zip(a, b):
            assert x.keys() == y.keys()
            for k in x:
                if x[k] != y[k]:
                    assert isclose(float(x[k]), float(y[k]), rel_tol=1e-7,
                                   abs_tol=1e-11), (name, k, x[k], y[k])
        print(name, len(a))

    def records(folder):
        rows = read(folder, 'budget.csv')
        data = {(r['graph'],float(r['h']),r['method'],r['objective']):r for r in rows}
        assert len(rows) == len(data) == 1040
        return data

    old, new = records(DATA), records(directory)
    assert old.keys() == new.keys()
    for metric in ('error', 'tv'):
        diff = max(abs(float(old[k][metric])-float(new[k][metric]))
                   for k in old if k[-1] == metric)
        print(metric, 'maximum objective change', diff)
        for h in (.04,.10,.20):
            graphs = sorted(g for g,t,m,k in old if t == h and m == 'one' and k == metric)
            assert len(graphs) == 42
            summaries = []
            for data in (old, new):
                a,b = [[float(data[g,h,m,metric][metric]) for g in graphs]
                       for m in ('one','two')]
                pairs = [(x,y) for g,x,y in zip(graphs,a,b) if metric != 'tv' or g != 'P3']
                augmented = [min(x,y) for x,y in zip(a,b)]
                assert median(augmented) == median(b)
                summaries.append((median(a),median(b),median(x/y for x,y in pairs),
                                  sum(x>y for x,y in pairs),sum(x<y for x,y in pairs)))
            print(h, summaries)
            assert all(isclose(x,y,rel_tol=1e-5) for x,y in zip(*summaries))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('replay', type=Path)
    compare(parser.parse_args().replay)
