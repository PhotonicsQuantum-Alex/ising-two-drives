"""Hold the sign pattern and rms bond strength fixed on eight regular supports."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.budget import DATA, trial
from experiments.prepare_benchmark import write


def run(folder):
    graphs = json.loads((DATA / 'graphs.json').read_text())
    rows = []
    for graph in graphs:
        if not graph['graph'].startswith('weighted'):
            continue
        rms = np.sqrt(np.mean([w*w for i, j, w in graph['edges']]))
        edges = [(i, j, w/rms) for i, j, w in graph['edges']]
        assert np.isclose(sum(w*w for i, j, w in edges), 12)
        fits = trial((dict(graph, edges=edges), .20, False))
        errors = {r['method']: r['error'] for r in fits if r['objective'] != 'tv'}
        rows.append(dict(graph=graph['graph'], rms=rms, one=errors['one'],
                         universal=errors['universal'], two=errors['two']))
    assert len(rows) == 8
    folder.mkdir(exist_ok=True, parents=True)
    write(folder / 'scale.csv', rows)
    ratios = np.array([r['one']/r['universal'] for r in rows])
    print('Median paired ratio, wins:', np.median(ratios), sum(ratios > 1))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DATA)
    run(parser.parse_args().output)
