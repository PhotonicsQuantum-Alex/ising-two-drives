"""Check the two Ising drives in physical order in the computational basis."""
from time import perf_counter

import numpy as np


def circuit(n, edges):
    a, b = (np.sqrt(11)-np.sqrt(3))/2, np.sqrt(3)
    z = (-1j-a*np.exp(2j*np.pi/3))/b
    np.testing.assert_allclose(abs(z), 1.)
    beta = np.pi/3, np.angle(z)/2
    gates = [(0., -beta[0]), (a, beta[0]-beta[1]), (b, beta[1])]
    states = np.arange(2**n)
    flips = states[:, None] ^ (1 << np.arange(n))
    spins = 1-2*((states[:, None] >> np.arange(n)) & 1)
    energy = sum(w*spins[:, i]*spins[:, j] for i, j, w in edges)
    S = sum(w*w for _, _, w in edges)
    psi = np.ones(len(states))/np.sqrt(len(states))

    def apply(h=None):
        # Propagate Taylor coefficients, or evaluate finite gates directly.
        vec = np.zeros((4 if h is None else 1, len(psi)), complex)
        vec[0] = psi
        for w, theta in gates:
            d = -1j*w*energy
            if h is None:
                vec[3] += d*vec[2] + d*d*vec[1]/2 + d**3*vec[0]/6
                vec[2] += d*vec[1] + d*d*vec[0]/2
                vec[1] += d*vec[0]
            else:
                vec *= np.exp(h*d)
            for flip in flips.T:
                vec = np.cos(theta/2)*vec-1j*np.sin(theta/2)*vec[:, flip]
        return vec

    target = np.array([psi, -energy*psi, (energy**2/2-S+1j*a*S/2)*psi])
    series = apply()
    error = max(np.linalg.norm(series[:3]-target, axis=1))
    assert error < 2e-12, error
    if n >= 4 and edges == [(i, i+1, 1.) for i in range(n-1)]:
        # These X-basis components first occur at order three.
        cubic = (series[3] + energy**3*psi/6)*psi
        pairs = spins[:, :-3]*spins[:, 3:]
        discrepancy = pairs.T @ cubic
        prediction = (4-a*a)*np.exp(4j*np.pi/3)
        np.testing.assert_allclose(discrepancy, prediction, rtol=0., atol=5.e-13)
        print("path distance-three max error", max(abs(discrepancy-prediction)))
    losses = []
    for h in (1/32, 1/512, 1/1024):
        exact = np.exp(-h*energy)
        exact /= np.linalg.norm(exact)
        trial, = apply(h)
        losses.append(np.linalg.norm(trial-np.vdot(exact, trial)*exact)**2)
    power = np.log2(losses[-2]/losses[-1])
    print(f"n={n} m={len(edges)} error={error:.3g} E(1/32)={losses[0]:.9g} slope={power:.6f}")
    assert abs(power-6) < .02


if __name__ == "__main__":
    start = perf_counter()
    for n in (3, 4, 10):
        circuit(n, [(i, i+1, 1.) for i in range(n-1)])
    circuit(10, [(i, (i+1) % 10, 1.) for i in range(10)])
    circuit(4, [(i, j, 1.) for j in range(4) for i in range(j)])
    circuit(5, [(0, 1, 1.), (1, 2, -np.sqrt(2)), (2, 0, .25),
                (2, 3, np.sqrt(3)), (3, 4, -.5)])
    print(f"Elapsed seconds {perf_counter()-start:.3f}")
