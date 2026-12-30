"""Save numerical series previously calculated inside the plotting routines."""
import numpy as np
from scipy.optimize import brentq

from ising_drives.ring import circuit, modes
from ising_drives.three_spin import state, target as sampler_target, metrics as sampler_metrics
from ising_drives.circuit import angles, energies, metrics, propagate, target
from ising_drives.motifs import constants
from ising_drives.observables import path_fidelity, signal
from .parent_energy import regular
from .paths import DATA
from .prepare_benchmark import write


def rings():
    rows = []
    for sign, tune in [(1, False), (1, True), (-1, True)]:
        b, r = sign*np.sqrt(3), np.sqrt(11)
        shift = (5*r/4-19*b/12, 55*b/24-9*r/8) if tune else (0., 0.)
        limit = ((17+b*r)/2 if tune else 61-43*b*r/9)
        for h in 2.**(-np.linspace(4, 10, 25)):
            loss = modes(1024, h, *circuit(sign, h, shift))
            rows.append(dict(n=1024, sign=sign, cubic=int(tune), h=h,
                             log_loss=loss, limit=limit))
    write(DATA/'ring_modes.csv', rows)


def sampler():
    zy = np.kron(np.eye(2), np.kron([[0, -1j], [1j, 0]], np.diag([1, -1])))
    rows, probabilities = [], []
    for h in np.array([.01,.02,.04,.06,.08,.10,.125,.15,.175,.20]):
        def mismatch(g):
            return np.sin(g)*np.sqrt(1-(1+np.cos(g))**-2)-np.tanh(2*h)
        gamma = brentq(mismatch, 0, .9, xtol=1e-15)
        beta = -np.arccos(1/(1+np.cos(gamma)))
        E, v = state(gamma, beta)
        t = sampler_target(E, h)
        loss, tv = sampler_metrics(v, t)
        assert tv < 2e-14
        u = np.tanh(h)
        lam = 2*u**2/(1+np.sqrt(1+4*u**2-u**4))
        rows.append(dict(h=h, gamma=gamma, beta=beta, tv=tv, error=loss,
                         phase=np.vdot(v, zy @ v).real, leading=-2*h/np.sqrt(3),
                         optimum=1-((1+lam)/(1+u**2))**2))
        for i, (p, q) in enumerate(zip(t**2, abs(v)**2)):
            probabilities.append(dict(h=h, bits=f'{i:03b}', target=p, sampler=q))
    write(DATA/'sampler.csv', rows)
    write(DATA/'probabilities.csv', probabilities)


def geometry():
    rows = []
    for d in range(2, 7):
        for sign in (1, -1):
            c, m = regular(d, sign)
            rows.append(dict(degree=d, sign=sign, C6_n=c, M6_n=m))
    write(DATA/'regular.csv', rows)


def paths():
    rows = []
    h = .05
    for L, x in enumerate([np.array([]), np.array([2*h,-np.pi/4]), angles(h)]):
        for n in np.unique(np.rint(np.geomspace(3,1e7,58)).astype(int)):
            rows.append(dict(h=h, drives=L, n=n, fidelity=path_fidelity(n,h,x)))
        for n in (3,5,8):
            E = energies(n, [(i,i+1,1.) for i in range(n-1)])
            F = 1-metrics(propagate(n,E,x),target(E,h))['error']
            assert abs(path_fidelity(n,h,x)-F) < 2e-14
    write(DATA/'path_fidelity.csv', rows)
    rows = []
    for h in (.10, .06, .02):
        for ell in np.linspace(.005, .03, 6):
            n = int(np.rint(ell/h**6))
            rows.append(dict(h=h, n=n, ell=ell, fidelity=path_fidelity(n,h,angles(h)),
                             limit=ell*(61-43*np.sqrt(33)/9)))
    write(DATA/'path_scaling.csv', rows)


def observables():
    rows = []
    path = [(0,1,1),(1,2,1),(2,3,1)]
    star = [(0,1,1),(0,2,1),(0,3,1)]
    for h in np.array([.005,.008,.012,.02,.03,.04,.06,.08]):
        for graph, edges, sites in [('path',path,[0,2]), ('path',path,[0,3]),
                                    ('star',star,[1,2,3,0])]:
            E = energies(4,edges)
            for L, sign in ([(1,1),(2,1)] if sites==[0,2] else [(2,1),(2,-1)]):
                x = angles(h,sign) if L==2 else np.array([2*h,-np.pi/4])
                value = signal(propagate(4,E,x),target(E,h),sites)
                if h == .005 and sites != [0,2]:
                    limit = -2*constants(sign)[-1 if graph=='star' else -2].imag
                    assert abs(value.imag/h**3-limit)<.05
                rows.append(dict(graph=graph, sites='-'.join(map(str,sites)), h=h, drives=L,
                                 sign=sign, delta_z=value.real, delta_y=value.imag))
    write(DATA/'observables.csv', rows)


if __name__ == '__main__':
    DATA.mkdir(parents=True, exist_ok=True)
    rings()
    sampler()
    geometry()
    paths()
    observables()
