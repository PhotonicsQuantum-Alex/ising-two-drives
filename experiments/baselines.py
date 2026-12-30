"""Additional comparison schedules used in the resource benchmark."""
import numpy as np
from mpmath import mp
from scipy.optimize import brentq
from ising_drives.circuit import system


def trial(energies, x, h, damping=0., cap=np.inf):
    """Fit the full real projective Jacobian and evolve all four angles."""
    n = len(energies).bit_length() - 1
    theta = np.array([x, 0., -x, 0.])
    psi, jac = system(theta, energies, n, return_jac=True)
    jac -= (jac @ psi.conj())[:, None] * psi
    force = -energies * psi
    design = np.vstack((jac.real.T, jac.imag.T, np.sqrt(damping) * np.eye(4)))
    rhs = np.r_[force.real, force.imag, np.zeros(4)]
    velocity = np.linalg.lstsq(design, rhs, rcond=1.e-12)[0]
    velocity *= min(1., cap / np.linalg.norm(velocity))
    residual = np.linalg.norm(velocity @ jac - force)**2
    state = system(theta + h * velocity, energies, n)[0]
    target = np.exp(-h * energies)
    target /= np.linalg.norm(target)
    error = np.linalg.norm(state - target * np.vdot(target, state))**2
    return error, residual, velocity


def design(frequencies):
    m = len(frequencies)
    x = mp.pi/(max(frequencies)+1)
    nodes = [j*x for j in range(1, m+1)]
    sine = mp.matrix([[2*mp.sin(g*p) for p in nodes] for g in frequencies])
    cosine = mp.matrix([[2*(mp.cos(g*p)-1) for p in nodes] for g in frequencies])
    a = mp.lu_solve(sine, mp.matrix([-g for g in frequencies]))
    t = mp.lu_solve(cosine, mp.matrix([-g*g/2 for g in frequencies]))
    first = [(s*p, s*b/2) for s in (1, -1) for p, b in zip(nodes, a)]
    k = first[:-1]+[(first[-1][0], 2*first[-1][1])]+first[-2::-1]
    r = [(s*p, b) for s in (1, -1) for p, b in zip(nodes, t)]
    inv = [(p, -b) for p, b in reversed(r)]
    circuits = {}
    for sign, (u, v, w) in [(1, (-1, 1, 0)), (-1, (0, -1, 1))]:
        gates = k+[(0, u)]+inv+[(0, v)]+r+[(0, w)]
        assert len(gates) == 8*m+2
        gamma = [p-q for (p, _), (q, _) in zip(gates, [(0, 0)]+gates)]
        assert abs(sum(map(abs, gamma))-14*m*x) < mp.mpf("1e-50")
        assert abs(sum(b*b for _, b in gates) -
                   (2+mp.fdot(a, a)+a[m-1]**2/2+4*mp.fdot(t, t))) < mp.mpf("1e-50")
        circuits[sign] = list(zip(gamma, [b for _, b in gates]))
    assert [g for g, _ in circuits[1]] == [g for g, _ in circuits[-1]]
    assert sorted(b for _, b in circuits[1]) == sorted(b for _, b in circuits[-1])
    return circuits


def three_drives(sign):
    y = brentq(lambda u: 4*u**3+u-2, 0, 1, xtol=1.e-15)
    theta, a = np.arcsin(1-y), 1/(2*y)
    beta = np.array([theta/2, np.pi/4, (np.pi-theta)/2])[::sign]
    w = np.array([a, -2*a, a])[::sign]
    z = np.exp(2j*beta)
    np.testing.assert_allclose([sum(w), w@z], [0, -1j], atol=1.e-13)
    eta = sum(w[i]*w[j]*(z[j]-z[i]) for j in range(3) for i in range(j))
    phase = sum(w[i]*w[j]*(z[j]*z[i].conjugate()).imag
                for j in range(3) for i in range(j))
    np.testing.assert_allclose([eta, phase], [sign, -sign*(1+y)], atol=1.e-13)
    mix = -np.diff(np.r_[0., beta, 0.])
    drive = np.r_[0., 2*w]
    np.testing.assert_allclose([abs(drive).sum(), abs(mix).sum(), drive@drive],
                               [4/y, np.pi-theta, 6/y**2], atol=1.e-13)
    return drive, mix, y
