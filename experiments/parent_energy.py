"""Check the degree law, direct state errors and finite-temperature parent energy."""
from argparse import ArgumentParser
from itertools import combinations, product
import json
from math import comb, sqrt
from pathlib import Path

import networkx as nx
import numpy as np

from ising_drives.motifs import adaptive, adaptive_pulses, amplitudes, branch
from experiments.prepare_benchmark import write
from experiments.paths import DATA
from ising_drives.circuit import angles, energies, eval_state, target


def quadrangle(q):
    """Incidence graph of the symplectic generalized quadrangle over F_q."""
    assert q in (2, 3)

    def project(v):
        factor = pow(next(x for x in v if x), -1, q)
        return tuple(factor*x % q for x in v)

    points = sorted({project(v) for v in product(range(q), repeat=4) if any(v)})
    lines = set()
    for u, v in combinations(points, 2):
        if sum(u[i]*v[i+2]-u[i+2]*v[i] for i in range(2)) % q == 0:
            line = {project([(a+t*b) % q for a, b in zip(u, v)]) for t in range(q)}
            lines.add(tuple(sorted(line | {v})))
    graph = nx.Graph()
    for i, line in enumerate(sorted(lines), len(points)):
        graph.add_edges_from((i, points.index(v)) for v in line)
    assert len(graph) == 2*(q+1)*(q*q+1) and nx.is_connected(graph)
    assert set(dict(graph.degree()).values()) == {q+1} and nx.girth(graph) == 8
    return len(graph), [(i, j, 1.) for i, j in sorted(graph.edges)]


def regular(d, sign):
    """C6/n and M6/n on regular graphs of girth at least seven."""
    paths = d*(d-1)**2/2 * (17+sign*sqrt(33))/2
    stars = comb(d, 3) * (30-2*sign*sqrt(33))
    return np.array([paths+stars, 2*paths+4*stars])


def prediction(n, edges, sign, variable):
    pair, four, u, v = amplitudes(n, edges, sign)
    stars = sum(abs(x)**2 for x in four.values())
    if variable:
        total, m2, q1 = adaptive(n, edges, sign)

        def schedule(h):
            a, b, phi, theta = adaptive_pulses(sign, h, m2, q1)
            return np.array([2*h*a, (phi-theta)/2, 2*h*b, theta/2])
    else:
        total = sum(abs(x)**2 for x in pair.values())+stars

        def schedule(h):
            return angles(h, sign, (u, v))
    return np.array([total, 2*total+2*stars])/n, schedule


def direct(n, edges, h, theta):
    """Avoid subtracting two O(1) expectations in either error."""
    energy = energies(n, edges)
    t = target(energy, h)
    y = eval_state(theta, energy, n)
    residual = y-t*np.vdot(t, y)
    loss = -np.log1p(-np.linalg.norm(residual)**2)
    idx = np.arange(len(energy))
    mu = 0.
    for i in range(n):
        up = idx[(idx & (1 << i)) == 0]
        down = up ^ (1 << i)
        # The conditional target is (t_up,t_down). Project onto its orthogonal ray.
        projected = (t[down]*y[up]-t[up]*y[down])/np.hypot(t[up], t[down])
        mu += np.linalg.norm(projected)**2
    return np.array([loss, mu])/n


def tree_energy(d, h, theta):
    """Exact central parent term for positive unit bonds on the radius-three tree."""
    g1, b1, g2, b2 = theta
    ket = np.array(list(product([1, -1], repeat=2)))

    def mixer(x):
        return np.array([[np.cos(x/2), -1j*np.sin(x/2)],
                         [-1j*np.sin(x/2), np.cos(x/2)]])

    # A spin history consists of its two Z signs just before the respective drives.
    edge = np.exp(-.5j*(ket*np.array([g1, g2]))@ket.T)
    kernel = np.kron(edge, edge.conj())
    i, j = ((1-ket)//2).T
    amp = mixer(b2)[:, j]*mixer(b1)[j, i]/sqrt(2)

    def doubled(x):
        return np.kron(x, x.conj())

    traced = doubled(amp[0])+doubled(amp[1])
    leaf = kernel @ traced
    middle = kernel @ (traced*leaf**(d-1))
    up, down = [kernel @ (doubled(row)*middle**(d-1)) for row in amp]
    value = 0j
    for k in range(d+1):
        field = 2*k-d
        q = np.exp(np.array([1, -1])*h*field)*[1, -1]
        q /= np.linalg.norm(q)
        value += comb(d, k)*np.dot(doubled(q@amp), up**k*down**(d-k))
    assert abs(value.imag) < 1e-12 and value.real >= 0
    return value.real


def run(output):
    rows = []
    for q in (2, 3):
        n, edges = quadrangle(q)
        d = q+1
        for sign in (1, -1):
            expected = regular(d, sign)
            for variable in (False, True):
                result, _ = prediction(n, edges, sign, variable)
                np.testing.assert_allclose(result, expected, rtol=1e-12)
            _, schedule = prediction(n, edges, sign, False)
            for h in (.005, .01, .02, .04, .08):
                m = tree_energy(d, h, schedule(h))/h**6
                rows.append(dict(graph=f'W({q})', n=n, sign=sign, mixers='fixed',
                                 h=h, C6_n=expected[0], M6_n=expected[1],
                                 scaled_log_loss='', scaled_energy=m))
                if h == .005:
                    assert abs(m/expected[1]-1) < .02

    with (DATA/'graphs.json').open() as handle:
        cases = [g for g in json.load(handle) if g['n'] <= 8]
    cases.append(dict(graph='pendant', n=4,
                      edges=[(0, 1, 1.), (0, 2, 1.), (1, 2, 1.), (2, 3, 1.)]))
    for case in cases:
        name, n, edges = case['graph'], case['n'], case['edges']
        for sign, variable in product((1, -1), (False, True)):
            if variable and name.startswith('dense'):
                continue  # K is parallel to W.
            expected, schedule = prediction(n, edges, sign, variable)
            for h in (2.**-10, 2.**-11, .01, .02):
                theta = schedule(h)
                actual = direct(n, edges, h, theta)/h**6
                rows.append(dict(graph=name, n=n, sign=sign,
                                 mixers='variable' if variable else 'fixed', h=h,
                                 C6_n=expected[0], M6_n=expected[1],
                                 scaled_log_loss=actual[0], scaled_energy=actual[1]))
                if name == 'C8' and h >= .01:
                    np.testing.assert_allclose(tree_energy(2, h, theta)/h**6,
                                               actual[1], rtol=.001)
                if name in ('C8', 'star', 'pendant') and h == 2.**-11:
                    np.testing.assert_allclose(actual, expected, rtol=.005)
    output.mkdir(exist_ok=True, parents=True)
    write(output/'parent.csv', rows)
    print(len(rows), 'state and tree checks')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DATA)
    run(parser.parse_args().output)
