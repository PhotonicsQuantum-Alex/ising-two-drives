"""General signed-graph cubic error of the two universal Ising drive branches.

Call optimize(n, edges, sign=1) to get the total optimized C6 and angular
shifts u,v in gamma=(a,b)*x+(u,v)*x**3, x=2h.  Call coefficient(n, edges,
sign=1, u=0., v=0.) for an arbitrary fixed pair of shifts.  Edge indices
are zero-based. Pass (i,j,w) triples or a {(i,j): w} dictionary.
"""
from collections import defaultdict
from itertools import combinations
from math import sqrt

import numpy as np


def terms(n, edges):
    """Return coupling, repeated-bond, length-three path and star vectors."""
    if isinstance(edges, dict):
        edges = ((i, j, w) for (i, j), w in edges.items())
    W = defaultdict(float)
    for i, j, w in edges:
        if not (0 <= i < n and 0 <= j < n and i != j):
            raise ValueError("invalid bond")
        W[tuple(sorted((i, j)))] += float(w)
    W = {e: w for e, w in W.items() if w}
    neighbors = [dict() for _ in range(n)]
    for (i, j), w in W.items():
        neighbors[i][j] = neighbors[j][i] = w
    degrees = [sum(t*t for t in row.values()) for row in neighbors]
    P, X = defaultdict(float), defaultdict(float)
    for (j, k), w in W.items():
        for i, left in neighbors[j].items():
            if i == k:
                continue
            for l, right in neighbors[k].items():
                if l != j and l != i:
                    P[tuple(sorted((i, l)))] += left*w*right
    for i, row in enumerate(neighbors):
        for j, k, l in combinations(row, 3):
            X[tuple(sorted((i, j, k, l)))] += row[j]*row[k]*row[l]
    V = {(i, j): w*(degrees[i]+degrees[j]-2*w*w) for (i, j), w in W.items()}
    return W, V, dict(P), dict(X)


def constants(sign):
    if sign not in (1, -1):
        raise ValueError("use sign=1 or sign=-1")
    g, b = sqrt(11), sign*sqrt(3)
    a, z = (g-b)/2, (-1+1j*b)/2
    Z = (-1j-a*z)/b
    r = (-(1+b*g)+1j*(5*g-9*b))/12
    f = (-(1+b*g)+1j*(g-5*b))/4
    p = (-(1+b*g)-1j*(3*g+b))/4
    s = (-(1+b*g)+1j*(5*b-g))/2
    return a, b, z, Z, r, f, p, s


def amplitudes(n, edges, sign, u=None, v=None):
    """Return pair and four-site errors after phase alignment, and the shifts."""
    W, V, P, X = terms(n, edges)
    a, b, z, Z, r, f, p, s = constants(sign)
    pair = {e: p*val for e, val in P.items()}
    for e, w in W.items():
        pair[e] = pair.get(e, 0j)+r*w**3+f*V[e]
    if u is None and v is None:
        S = sum(w*w for w in W.values())
        avg = sum(w*pair[e] for e, w in W.items())/S if S else 0j
        goal = avg/(4j)
        u = 2*b*(goal.conjugate()*Z).imag
        v = 2*b*(z.conjugate()*goal).imag
    for e, w in W.items():
        pair[e] -= 4j*(u*z+v*Z)*w
    return pair, {e: s*t for e, t in X.items()}, u, v


def _result(n, edges, sign, u, v):
    pair, four, u, v = amplitudes(n, edges, sign, u, v)
    C6 = sum(abs(t)**2 for row in (pair, four) for t in row.values())
    return C6, u, v


def optimize(n, edges, sign=1):
    """Return (total C6, u, v) minimizing over both cubic angle shifts."""
    return _result(n, edges, sign, None, None)


def coefficient(n, edges, sign=1, u=0., v=0.):
    """Return the total loss coefficient for the given cubic shifts."""
    return _result(n, edges, sign, u, v)[0]


def controls(par):
    """Real and imaginary parts of the two moment constraints in row order."""
    a, b, phi, theta = par
    z, Z = np.exp(1j*np.array([phi, theta]))
    m = a*z+b*Z
    q = -a*(a+2*b)*z-b*b*Z
    return np.array([m.real, m.imag, q.real, q.imag])


def branch(sign):
    a, b, z, Z, *_ = constants(sign)
    return np.array([a, b, np.angle(z), np.angle(Z)])


def jacobian(par):
    a, b, phi, theta = par
    z, Z = np.exp(1j*np.array([phi, theta]))
    m = np.array([z, Z, 1j*a*z, 1j*b*Z])
    q = np.array([-2*(a+b)*z, -2*(a*z+b*Z), -1j*a*(a+2*b)*z, -1j*b*b*Z])
    return np.stack([m.real, m.imag, q.real, q.imag])


def two_hop(n, W):
    neighbors = [dict() for _ in range(n)]
    for (i, j), w in W.items():
        neighbors[i][j] = neighbors[j][i] = w
    F = defaultdict(float)
    for row in neighbors:
        for i, j in combinations(row, 2):
            F[tuple(sorted((i, j)))] += row[i]*row[j]
    return F


def adaptive(n, edges, sign=1):
    """Return (C6,m2,q1) of full optimization via m=-i+m2*h², q=1+q1*h."""
    W, *_ = terms(n, edges)
    F = two_hop(n, W)
    pair, four, *_ = amplitudes(n, W, sign, 0., 0.)
    keys = sorted(W.keys() | F.keys() | pair.keys())
    design = np.array([[W.get(e, 0.), F.get(e, 0.)] for e in keys])
    d = np.array([pair.get(e, 0j) for e in keys])
    coeff, _, rank, _ = np.linalg.lstsq(design, d, rcond=1.e-12)
    if rank != 2:
        raise ValueError("adaptive branch proof requires W and the two-hop vector independent")
    residual = d-design@coeff
    value = np.linalg.norm(residual)**2+sum(abs(t)**2 for t in four.values())
    return value, -1j*coeff[0], -coeff[1]


def adaptive_pulses(sign, h, m2, q1):
    """Invert the four real constraints on the branch at small positive h."""
    m, q = -1j+h*h*m2, 1+h*q1
    wanted = np.array([m.real, m.imag, q.real, q.imag])
    p = branch(sign)
    for _ in range(7):
        p -= np.linalg.solve(jacobian(p), controls(p)-wanted)
    np.testing.assert_allclose(controls(p), wanted, rtol=0., atol=2.e-13)
    return p


def pair_drive(sign):
    """Return the two unit weights and the phase selected by sign."""
    return (-2., 1.), (1. if sign == 1 else np.exp(2j*0.2815))


def machine_pulses():
    """Weights and phases for the universal correction after two drives."""
    a, b, z1, z2, *_ = constants(1)
    K = a*z1+b*z2
    ratio = K*K/(a*a*z1*z1+b*b*z2*z2+2*a*b*z1*z2)
    s = np.array([1., -1.])
    target = np.array([1., 0.])
    P = np.array([[1., 1.],
                  [ratio.real-ratio.imag, ratio.real+ratio.imag]])
    alpha = np.linalg.solve(P, target)
    return 2*K*alpha[0], 2*K*alpha[1]


def constant_pair(stage):
    """(slope=2c+3d, intercept=2e+3f) for C = 2c e_m 3d e_n star."""
    return {
        (1, 1): (35/2, 15/2),
        (1, 2): (33/2, 15/2),
        (2, 1): (35/2, 15/2),
        (2, 2): (21/2, 15/2),
    }[stage]


def _err_pair(n, edges, sign, u=None, v=None):
    """Phase-aligned cubic amplitude for one pair (not used in the optimum)."""
    return None

def check_algebra():
    import sympy as sy

    g, i = sy.sqrt(11), sy.I
    for sign in (1, -1):
        b = sign*sy.sqrt(3)
        a, z = (g-b)/2, (-1+i*b)/2
        Z = (-i-a*z)/b
        m = sy.Matrix([[z, Z, i*a*z, i*b*Z]])
        q = sy.Matrix([[-2*(a+b)*z, -2*(a*z+b*Z), -i*a*(a+2*b)*z, -i*b*b*Z]])
        jac = sy.Matrix([sy.re(m), sy.im(m), sy.re(q), sy.im(q)])
        det = -(33+9*g*b)/8
        assert sy.simplify(jac.det()-det) == 0
        np.testing.assert_allclose(np.linalg.det(jacobian(branch(sign))), float(det))
        # Enumerate assignments of an unordered triple to the two drives.
        # The phase of a rotated product depends on its net excitation change.
        from itertools import product
        from math import factorial
        from collections import Counter

        def raw(triple):
            final = set()
            for edge in triple:
                final ^= set(edge)
            total = 0
            for assigned in product((1, 2), repeat=3):
                first = set()
                for edge, label in zip(triple, assigned):
                    if label == 1:
                        first ^= set(edge)
                k = assigned.count(1)
                d = (len(final)-len(first))//2
                total += a**k*b**(3-k)*z**(len(first)//2)*(Z**d if d >= 0 else sy.conjugate(Z)**(-d))
            denominator = np.prod([factorial(m) for m in Counter(triple).values()])
            return sy.expand(i*total/int(denominator))

        r, f = (-(1+b*g)+i*(5*g-9*b))/12, (-(1+b*g)+i*(g-5*b))/4
        p, s = (-(1+b*g)-i*(3*g+b))/4, (-(1+b*g)+i*(5*b-g))/2
        phase = -1+i*a/2
        e = (0, 1)
        tests = [
            ((e, e, e), r-sy.Rational(1, 6)-phase),
            ((e, e, (1, 2)), f-sy.Rational(1, 2)-phase),
            ((e, e, (2, 3)), -sy.Rational(1, 2)-phase),
            ((e, (1, 2), (2, 3)), p-1),
            ((e, (0, 2), (0, 3)), s-1),
            ((e, (1, 2), (0, 2)), 3-i*(g+3*b)/2),
            ((e, (1, 2), (3, 4)), -1),
            ((e, (2, 3), (4, 5)), -1),
        ]
        for triple, expected in tests:
            assert sy.expand(raw(triple)-expected) == 0, triple
        np.testing.assert_allclose(constants(sign), list(map(complex, (a, b, z, Z, r, f, p, s))))
        print("Symbolic checks", sign, "determinant", det, "all 8 triple classes")


def physical(n, W, sign, u, v, h=None, tuned=None):
    """Independent computational-basis pulse propagation, with phase aligned initially."""
    labels = np.arange(1 << n)
    spins = 1-2*((labels[:, None] >> np.arange(n)) & 1)
    E = sum(w*spins[:, i]*spins[:, j] for (i, j), w in W.items())
    p = branch(sign) if tuned is None else adaptive_pulses(sign, h, *tuned)
    beta = p[2:]/2
    psi = np.full(len(E), 1/np.sqrt(len(E)))
    y = np.zeros((4 if h is None else 1, len(E)), complex)
    y[0] = psi
    for a, shift, theta in zip((0., *p[:2]), (0., u, v), (-beta[0], beta[0]-beta[1], beta[1])):
        d = -1j*a*E
        extra = -4j*shift*E
        if h is None:
            y[3] += d*y[2]+d*d*y[1]/2+(d**3/6+extra)*y[0]
            y[2] += d*y[1]+d*d*y[0]/2
            y[1] += d*y[0]
        else:
            y *= np.exp(h*d+h**3*extra)
        for index in range(n):
            y = np.cos(theta/2)*y-1j*np.sin(theta/2)*y[:, labels ^ (1 << index)]
    if h is not None:
        target = np.exp(-h*E)
        target /= np.linalg.norm(target)
        loss = np.linalg.norm(y[0]-target*np.vdot(target, y[0]))**2
        return -np.log1p(-loss)/h**6
    a, b, *_ = constants(sign)
    var = np.mean(E**2)
    tri = sum(W.get((i, j), 0)*W.get((j, k), 0)*W.get((i, k), 0)
              for i, j, k in combinations(range(n), 3))
    np.testing.assert_allclose(np.mean(E**3), 6*tri, atol=2.e-12)
    y[3] -= 1j*a*var*y[1]/2
    y[3] += 1j*(sqrt(11)+3*b)*tri*psi/2
    y[2] -= 1j*a*var*psi/2
    expected = np.array([psi, -E*psi, (E**2/2-var)*psi,
                         (-E**3/6+var*E+4*tri)*psi], dtype=complex)
    pair, four, *_ = amplitudes(n, W, sign, u, v)
    for key, amp in list(pair.items())+list(four.items()):
        expected[3] += amp*spins[:, key].prod(axis=1)*psi
    return max(np.linalg.norm(y-expected, axis=1))


def examples():
    yield "C8", 8, {(i, i+1): 1 for i in range(7)} | {(0, 7): 1}
    yield "star", 4, {(0, i): 1 for i in range(1, 4)}
    yield "P7", 7, {(i, i+1): 1 for i in range(6)}
    yield "K4", 4, dict.fromkeys(combinations(range(4), 2), 1)
    yield "kite", 4, {(0, 1): 1, (1, 2): 1, (0, 2): 1, (2, 3): 1}
    yield "weighted tail", 5, {(0, 1): 1., (1, 2): -sqrt(2), (0, 2): .25,
                              (2, 3): sqrt(3), (3, 4): -.5}
    yield "unequal", 3, {(0, 1): 1, (1, 2): 2, (0, 2): -3}
    yield "frustrated", 4, {(0, 1): 1, (1, 2): 1, (2, 3): 1, (0, 3): -1}
    yield "matching", 6, {(0, 1): 1, (2, 3): 1, (4, 5): 1}
    yield "signed K6", 6, {(i, j): 1 if i == 0 or j-i in (1, 4) else -1
                            for i, j in combinations(range(6), 2)}
    yield "grid", 9, {(i, j): 1 for i, j in combinations(range(9), 2)
                      if j-i == 3 or (j-i == 1 and i//3 == j//3)}
    for n in (5, 8):
        rng = np.random.default_rng(1701+n)
        yield f"dense{n}", n, {e: rng.uniform(-1., 1.) for e in combinations(range(n), 2)}


def check():
    check_algebra()
    worst = 0.
    for name, n, W in examples():
        print(name, "sign, straight, fixed phases, full, measured fixed and full (per spin)")
        for sign in (1, -1):
            straight = coefficient(n, W, sign)
            opt, u, v = optimize(n, W, sign)
            a, b, *_ = constants(sign)
            if name in ("C8", "star"):
                np.testing.assert_allclose([u, v], [5*sqrt(11)/4-19*b/12, 55*b/24-9*sqrt(11)/8])
                prediction = ((17+b*sqrt(11))/2 if name == "C8" else (30-2*b*sqrt(11))/4)
                np.testing.assert_allclose(opt/n, prediction)
            elif name in ("matching", "signed K6", "frustrated"):
                np.testing.assert_allclose(opt, 0., atol=1.e-12)
            for U, V in [(0., 0.), (u, v), (.75, -1.25)]:
                worst = max(worst, physical(n, W, sign, U, V))
            val = physical(n, W, sign, u, v, h=2.**-10)
            if opt > 1.e-12:
                assert abs(val-opt) < .05*opt, (name, val, opt)
            else:
                # With a zero coefficient, check the stronger O(h^8) bound
                # by halving the step instead of imposing a relative test.
                next_value = physical(n, W, sign, u, v, h=2.**-11)
                print("  zero-C6 table, half-step scaled loss per spin", next_value/n)
                assert next_value <= .27*val+1.e-10
            full, measured = np.nan, np.nan
            weights, *_ = terms(n, W)
            F = two_hop(n, weights)
            if abs(sum(W[e]*F[e] for e in W)**2-sum(w*w for w in W.values())*
                   sum(t*t for t in F.values())) > 1.e-10:
                full, m2, q1 = adaptive(n, W, sign)
                measured = physical(n, W, sign, 0., 0., h=2.**-10, tuned=(m2, q1))
                if name == "kite":
                    smaller = physical(n, W, sign, u, v, h=2.**-11)
                    tuned = physical(n, W, sign, 0., 0., h=2.**-11, tuned=(m2, q1))
                    for exact, coarse, fine in [(opt, val, smaller), (full, measured, tuned)]:
                        print("  pendant relative gaps", abs(coarse/exact-1), abs(fine/exact-1))
                        assert .45 < abs((fine-exact)/(coarse-exact)) < .55
                assert full <= opt+1.e-8
                assert abs(measured-full) < .05*max(1., full), (name, full, measured)
            print("  ", sign, *(f"{t/n:.8f}" for t in (straight, opt, full, val, measured)))
    print("Maximum state coefficient error", worst)
    assert worst < 1.e-10


if __name__ == "__main__":
    check()
