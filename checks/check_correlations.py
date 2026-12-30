"""Check local reconstruction and the global path bound by state evolution."""
from itertools import combinations

import mpmath as mp
import numpy as np


from ising_drives.circuit import state


def evolve(n, edges, x, h):
    states = range(2**n)
    energy = [sum(w * (-1)**(((s >> i) ^ (s >> j)) & 1)
                  for (i, j), w in edges.items()) for s in states]
    norm = mp.sqrt(len(states))

    def drive(state, angle):
        return [z * mp.expj(-angle*e/2) for e, z in zip(energy, state)]

    psi = [1/norm] * len(states)
    first = drive(psi, x)
    column = drive([-mp.j/2 * sum(first[s ^ (1 << i)] for i in range(n))
                    for s in states], -x)
    mean = sum(column) / len(states)
    mixer = [z - mean for z in column]
    drives = [-mp.j * e / norm for e in energy]
    target_velocity = [-e / norm for e in energy]

    def inner(a, b):
        return mp.re(mp.fdot(a, b, conjugate=True))

    # Identical drive columns share a common velocity in the minimum-norm fit.
    columns = [drives, mixer]
    gram = mp.matrix([[inner(a, b) for b in columns] for a in columns])
    rhs = mp.matrix([inner(a, target_velocity) for a in columns])
    v, b = mp.lu_solve(gram, rhs)
    state = drive(psi, x + h*v)
    cosine, sine = mp.cos(h*b/2), -mp.j * mp.sin(h*b/2)
    for i in range(n):
        state = [cosine*state[s] + sine*state[s ^ (1 << i)] for s in states]
    state = drive(state, -x + h*v)
    target = [mp.exp(-h*e) for e in energy]
    target_norm = mp.sqrt(inner(target, target))
    target = [z / target_norm for z in target]
    return energy, state, target


def pauli(state, sites, y=False):
    """One Y at sites[0] if requested, and Z on all remaining sites."""
    mask = sum(1 << i for i in sites)
    flip = 1 << sites[0] if y else 0
    phase = mp.j if y else 1
    return mp.re(sum(mp.conj(state[s ^ flip]) * phase * (-1)**((s & mask).bit_count()) * z
                     for s, z in enumerate(state)))


def reconstruction():
    # The triangle gives common support of the rotation and residual signals.
    edges = {(0, 1): 1, (0, 2): -2, (1, 2): 3, (2, 3): 2, (3, 4): -1}
    pairs = list(combinations(range(5), 2))
    w = mp.zeros(5)
    for (i, j), value in edges.items():
        w[i, j] = w[j, i] = value
    a = mp.matrix([w[i, j] for i, j in pairs])
    f = w*w
    b = mp.matrix([f[i, j] for i, j in pairs])
    b -= a * (mp.fdot(a, b)/mp.fdot(a, a))
    assert any(x*y for x, y in zip(a, b))
    for c in (mp.mpf('0.5'), mp.mpf('1.5')):
        error = []
        for power in (6, 10, 14):
            h = mp.power(10, -power)
            x = c*mp.sqrt(h)
            _, trial, target = evolve(5, edges, x, h)
            y = mp.matrix([pauli(trial, pair, y=True) for pair in pairs])
            pred = h*x*b - (2*h*h/x)*a
            loss = 1-abs(mp.fdot(target, trial))**2
            error.append(max(mp.norm(y-pred)/mp.norm(pred),
                             abs(mp.fdot(y, y)/(4*loss)-1)))
        assert error[0] > error[1] > error[2] and error[2] < mp.mpf('1e-10')
        print('local reconstruction', c, [mp.nstr(x, 5) for x in error])


def path_bound():
    rng = np.random.default_rng(5849)
    worst = 0.
    for depth in (1, 2, 3):
        r = 2*depth+1
        n = 2*r+1
        sites = np.arange(0, n, r)
        z = 1-2*((np.arange(2**n)[:, None] >> np.arange(n)) & 1)
        energies = (z[:, :-1]*z[:, 1:]).sum(axis=1)
        bonds = z[:, sites[:-1]]*z[:, sites[1:]]
        labels = ((1-bonds)//2) @ (1 << np.arange(len(sites)-1))
        outcomes = 1-2*((np.arange(4)[:, None] >> np.arange(2)) & 1)
        angles = rng.uniform(-np.pi, np.pi, size=(6, 2*depth))
        trials = state(angles, energies, n)
        for trial in trials:
            p = np.bincount(labels, weights=abs(trial)**2)
            worst = max(worst, abs(p-.25).max())
        for h in (.03125, .5, 1.):
            target = np.exp(-h*energies)
            target /= np.linalg.norm(target)
            t = np.tanh(2*h)
            q = np.bincount(labels, weights=target**2)
            theory = np.prod((1+(-t)**r*outcomes)/2, axis=1)
            worst = max(worst, abs(q-theory).max())
            bound = ((1+np.sqrt(1-t**(2*r)))/2)**2
            assert np.max(abs(trials @ target)**2) <= bound + 1.e-12
    print('maximum bond-distribution discrepancy', worst)
    assert worst < 1.e-12


if __name__ == '__main__':
    with mp.workdps(90):
        reconstruction()
    path_bound()
