import math
import numpy as np
from ising_drives.three_spin import state, target, metrics


def check_global_optimum():
    # Compare exact maximizing angles with physical gates and arbitrary controls.
    rng = np.random.default_rng(2814)
    worst = 0.
    for h in (0.001, 0.01, 0.1, 0.5, 1., 4.):
        t = np.tanh(h)
        rho = np.sqrt(1 + 4*t*t - t**4)
        lam = 2*t*t/(1+rho)
        v = lam/rho
        bound = 1 - ((1+lam)/(1+t*t))**2
        for sign in (1, -1):
            x = sign*np.sqrt(v/(1-v))
            gamma = 2*np.arctan(x)
            beta = -.5*np.angle(2j*t*x - t*t*x*x)
            bonds, trial = state(gamma, beta)
            goal = target(bonds, h)
            loss, _ = metrics(trial, goal)
            worst = max(worst, abs(loss-bound))
        for gamma, beta in [(np.pi, 0.), *rng.uniform(-np.pi, np.pi, (64,2))]:
            _, trial = state(gamma, beta)
            assert metrics(trial, goal)[0] >= bound-2e-14
    print("Maximum discrepancy at exact optimum", worst)
    assert worst < 2e-14


def main():
    check_global_optimum()
    for h in (1 / 1024, 1 / 2048, 1 / 4096):
        bonds, v = state(2 * h, -np.pi / 4)
        e = target(bonds, h)
        loss, tv = metrics(v, e)
        print(f"linear coherent h={h:g} loss/h4={loss / h**4:.6f} TV/h2={tv / h**2:.6f}")
        assert abs(loss / h**4 - 2) < 2e-3
        assert abs(tv / h**2 - 1) < 1e-3

    for h in (1 / 1024, 1 / 2048, 1 / 4096):
        bonds, v = state(4 * h / np.sqrt(3), -np.pi / 3)
        e = target(bonds, h)
        loss, tv = metrics(v, e)
        print(f"lin h={h:g} loss/h2={loss / h**2:.6f} TV/h3={tv / h**3:.6f}")
        assert abs(loss / h**2 - 2 / 3) < 1e-3
        assert abs(tv / h**3 - 8 / 9) < 2e-3

    # The first spin is the least significant bit in state().
    zy = np.kron(np.eye(2), np.kron([[0, -1j], [1j, 0]], np.diag([1, -1])))
    for h in (0.01, 1e-3, 1e-4):
        s = math.tanh(2 * h)
        # Solve cos(beta)=1/(1+cos(gamma)) and s/sin(gamma)=-sin(beta).
        lo, hi = 0., 0.9
        def f(g):
            return math.sqrt(max(0., math.cos(g) * (2 + math.cos(g)))) / (1 + math.cos(g)) * math.sin(g) - s
        blo, bhi = lo, hi
        for _ in range(100):
            mid = (blo + bhi) / 2
            if f(mid) < 0:
                blo = mid
            else:
                bhi = mid
        gamma = (blo + bhi) / 2
        beta = -math.acos(1 / (1 + math.cos(gamma)))
        bonds, v = state(gamma, beta)
        e = target(bonds, h)
        loss, tv = metrics(v, e)
        print(f"exact h={h:g} gamma={gamma:.9f} beta={beta:.9f} loss/h2={loss / h**2:.6f} TV={tv:.3g}")
        signal = np.vdot(v, zy @ v).real
        print(f"Z1Y2/h={signal/h:.9f}")
        assert abs(np.vdot(e, zy @ e)) < 1e-14
        assert abs(signal/h + 2/np.sqrt(3)) < 10*h**2
        assert tv < 1e-12
        assert abs(loss / h**2 - 2 / 3) < 4e-3


if __name__ == "__main__":
    main()
