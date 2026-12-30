"""Two drives on a positive unit Ising ring.

Check both signs of the second drive, with and without cubic retiming.
The symbolic check uses the rotated two-by-two matrices directly. The finite
tests use chronological physical gates in the modes and in the full spin basis.
No files are read or written.
"""
from math import factorial

import numpy as np
import sympy as sy
from ising_drives.ring import circuit, modes


def series(sign):
    c, s = sy.symbols('c s', real=True)
    a, b = (sy.sqrt(11)-sign*sy.sqrt(3))/2, sign*sy.sqrt(3)
    z = (-1+sy.I*b)/2
    Z = (-sy.I-a*z)/b
    assert sy.expand(Z*Z.conjugate()) == 1
    d = -a*b*(1-Z)*(1-z*Z.conjugate())
    r = (sy.I*((a**3/6+a*b*b/2)*z+(b**3/6+b*a*a/2)*Z)
         -sy.Rational(1, 3)-(a*a+b*b)/2-a*b*z*Z.conjugate())
    d, r = sy.expand(d), sy.expand(r)
    assert sy.expand(d+1+a*b/2+sy.I*(3*a/2+b)) == 0
    assert sy.expand(d*d.conjugate()-10-a*b) == 0
    wish = sy.expand(-sy.I*(r+d/4))
    mat = sy.Matrix([[sy.re(z), sy.re(Z)], [sy.im(z), sy.im(Z)]])
    assert sy.simplify(mat.det()-1/(2*b)) == 0
    da, db = [sy.simplify(t) for t in mat.inv()*sy.Matrix([sy.re(wish), sy.im(wish)])]
    print("sign", sign, "D", d, "R", r, "cubic shifts in x=2h", da, db)

    def reduce_poly(expr):
        return sy.rem(sy.expand(expr), s*s+c*c-1, s)

    identity = sy.eye(2)
    vacuum = sy.Matrix([1, 0])
    H = sy.Matrix([[-c, s], [s, c]])
    target = [(identity if j % 2 == 0 else H)*vacuum*(-1)**j/factorial(j)
              for j in range(4)]
    for adjust in (0, 1):
        u = [vacuum]+[sy.zeros(2, 1)]*3
        for w, phase, shift in [(a, z, da), (b, Z, db)]:
            block = sy.Matrix([[-c, s*phase.conjugate()], [s*phase, c]])
            gate = [(identity if j % 2 == 0 else block)*(-sy.I*w)**j/factorial(j)
                    for j in range(4)]
            gate[3] -= sy.I*adjust*shift*block
            u = [sum((gate[j]*u[i-j] for j in range(i+1)), sy.zeros(2, 1))
                 .applyfunc(reduce_poly) for i in range(4)]
        coeff = [reduce_poly(sum(target[j][0]*u[i-j][1]-target[j][1]*u[i-j][0]
                                 for j in range(i+1))) for i in range(4)]
        assert coeff[:3] == [0]*3
        assert reduce_poly(coeff[3]-s*(r+d*c*c-adjust*(r+d/4))) == 0
        # Multiply by 2^6 for conversion from x^6 to h^6.
        poly = sy.Poly(64*reduce_poly(coeff[3]*coeff[3].conjugate()), c)
        assert poly.degree() <= 6
        value = sum(poly.nth(2*j)*sy.binomial(2*j, j)/4**j for j in range(4))/2
        expected = ((17+sign*sy.sqrt(33))/2 if adjust
                    else 61-43*sign*sy.sqrt(33)/9)
        assert sy.simplify(value-expected) == 0
        print("  adjusted", adjust, "exact coefficient", value, float(value))
    return tuple(map(float, (da, db)))


def spin_loss(n, h, gamma, beta):
    """Use physical drives and mixers in the Z basis, dropping the initial phase."""
    labels = np.arange(1 << n)
    spins = 1-2*((labels[:, None] >> np.arange(n)) & 1)
    E = (spins*np.roll(spins, -1, axis=1)).sum(axis=1)
    u = np.full(len(E), 1/np.sqrt(len(E)), complex)
    for g, m in zip(gamma, [beta[0]-beta[1], beta[1]]):
        u *= np.exp(-.5j*g*E)
        for i in range(n):
            u = np.cos(m/2)*u-1j*np.sin(m/2)*u[labels ^ (1 << i)]
    target = np.exp(-h*E)
    target /= np.linalg.norm(target)
    return -np.log1p(-np.linalg.norm(u-target*np.vdot(target, u))**2)


def verify():
    rng = np.random.default_rng(6042)
    worst = 0.
    count = 0
    for n in (8, 10, 12, 14):
        for _ in range(5):
            gamma, beta = rng.uniform(-np.pi, np.pi, (2, 2))
            h = rng.uniform(.01, .2)
            exact = spin_loss(n, h, gamma, beta)
            value = modes(n, h, gamma, beta)
            worst = max(worst, abs(np.exp(-exact)-np.exp(-value)))
            count += 1
    for sign in (1, -1):
        corrections = series(sign)
        for adjusted, shift in enumerate(((0., 0.), corrections)):
            expected = ((17+sign*np.sqrt(33))/2 if adjusted
                        else 61-43*sign*np.sqrt(33)/9)
            for n in (8, 10, 12, 14):
                for h in (1/8, 1/32, 1/128):
                    args = circuit(sign, h, shift)
                    exact = spin_loss(n, h, *args)
                    value = modes(n, h, *args)
                    worst = max(worst, abs(np.exp(-exact)-np.exp(-value)))
                    count += 1
            for n in (8, 10, 64, 4096):
                h = 2.**-10
                args = circuit(sign, h, shift)
                value = modes(n, h, *args)/(n*h**6)
                print("  n", n, "adjusted", adjusted, "coefficient", value,
                      "relative difference", value/expected-1)
                np.testing.assert_allclose(value, expected, rtol=.001)
                if n == 8:
                    physical = spin_loss(n, h, *args)/(n*h**6)
                    np.testing.assert_allclose(physical, value, rtol=0., atol=1.e-6)
                    print("  n=8 full physical coefficient", physical)
    print(count, "finite comparisons, maximum absolute fidelity difference", worst)
    assert worst < 1.e-12


if __name__ == "__main__":
    verify()
