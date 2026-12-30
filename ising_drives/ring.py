"""Fermionic momentum blocks on even unit rings."""
import numpy as np


def circuit(sign, h, shift):
    x = 2*h
    b = sign*np.sqrt(3.)
    a = (np.sqrt(11.)-b)/2
    z = (-1+1j*b)/2
    Z = (-1j-a*z)/b
    gamma = np.array([a, b])*x+np.asarray(shift)*x**3
    beta = np.angle([z, Z])/2
    return gamma, beta


def modes(n, h, gamma, beta):
    """Apply an initial mixer, two drives and their following mixers."""
    k = np.pi*np.arange(1, n, 2)/n
    s, c = np.sin(k), np.cos(k)
    u = np.exp(1j*beta[0])*np.ones_like(s, complex)
    v = np.zeros_like(u)
    for g, m in zip(gamma, [beta[0]-beta[1], beta[1]]):
        q, r = np.cos(g), -1j*np.sin(g)
        u, v = ((q*u+r*(s*v-c*u))*np.exp(-1j*m),
                (q*v+r*(s*u+c*v))*np.exp(1j*m))
    y = np.tanh(2*h)
    det = (1+c*y)*v+s*y*u
    # Compare to the determinant polynomial without using the Taylor series.
    z, Z = np.exp(2j*beta)
    a, b = np.sin(gamma)
    e, f = np.cos(gamma)
    p = a*f*z+e*b*Z
    r0 = -1j*p+y*(e*f-a*b*z*Z.conjugate())
    r1 = -a*b*(z-Z)+1j*y*(a*f+e*b-p)
    r2 = -y*a*b*(1-Z)*(1-z*Z.conjugate())
    np.testing.assert_allclose(det, s*(r0+c*(r1+c*r2)), atol=2.e-15, rtol=0.)
    np.testing.assert_allclose(np.mean(abs(det)**2)/2,
                               (abs(r0+r2/4)**2+abs(r1/2)**2+abs(r2/4)**2)/4,
                               atol=2.e-15)
    return -np.log1p(-abs(det)**2/((1+c*y)**2+(s*y)**2)).sum()
