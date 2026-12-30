"""Coherent Gibbs states, Ising drives and forward differentiation.

Sites are zero-based. Spin zero is the least significant bit of the basis index.
Each consecutive angle pair applies one Ising drive and then a uniform mixer.
"""
import numpy as np
from scipy.special import kl_div
from .motifs import constants, coefficient, optimize


def state(theta, energies, n):
    # Each layer is a diagonal Ising phase followed by equal single-qubit X rotations.
    m = len(theta)
    psi = np.full((m, 2**n), 2**(-n/2), dtype=complex)
    for drive, mix in theta.T.reshape(-1, 2, m):
        psi *= np.exp(-.5j * drive[:, None] * energies)
        c = np.cos(mix/2)[:, None, None]
        s = -1j * np.sin(mix/2)[:, None, None]
        for bit in range(n):
            parts = psi.reshape(m, -1, 2, 2**bit)
            a, b = parts[:, :, 0], parts[:, :, 1]
            a[:], b[:] = c*a + s*b, s*a + c*b
    return psi


def system(theta, energies, n, *, return_jac=False):
    # Forward differentiation, stacking the state and the derivatives with
    # respect to parameters introduced so far. The mixer generator commutes
    # with its rotation, so its derivative uses the rotated amplitudes.
    p = np.empty((len(theta)+1, len(energies)), complex)
    p[0] = 2**(-n/2)
    for k in range(0, len(theta), 2):
        p[:k+1] *= np.exp(-.5j*theta[k]*energies)
        p[k+1] = -.5j*energies*p[0]
        c, s = np.cos(theta[k+1]/2), -1j*np.sin(theta[k+1]/2)
        for bit in range(n):
            parts = p[:k+2].reshape(k+2, -1, 2, 2**bit)
            a, b = parts[:, :, 0], parts[:, :, 1]
            a[:], b[:] = c*a + s*b, s*a + c*b
        p[k+2] = 0
        for bit in range(n):
            p[k+2] += p[0].reshape(-1, 2, 2**bit)[:, ::-1].reshape(-1)
        p[k+2] *= -.5j
    jac = p[1:]
    if return_jac:
        return p[0], jac
    return p[0], (jac.conj() @ jac.T).real, -(jac.conj() @ (energies*p[0])).real


def energies(n, edges):
    z = 1-2*((np.arange(1 << n)[:,None] >> np.arange(n)) & 1)
    return sum(w*z[:,i]*z[:,j] for i,j,w in edges)


def target(E, h):
    t = np.exp(-h*E)
    return t/np.linalg.norm(t)


def metrics(y, t):
    p, q = abs(y)**2, t**2
    err = np.linalg.norm(y-t*np.vdot(t, y))**2
    return dict(error=err, tv=abs(p-q).sum()/2, kl=kl_div(p,q).sum(),
                h2=np.linalg.norm(np.sqrt(p)-t)**2/2)


def angles(h, sign=1, shifts=(0., 0.)):
    a,b,z,Z = constants(sign)[:4]
    beta = np.angle([z,Z])/2
    g = np.array([a,b])*2*h+np.asarray(shifts)*(2*h)**3
    return np.array([g[0],beta[0]-beta[1],g[1],beta[1]])


def rules(n, edges):
    """Label, callable, optional leading log-loss coefficient."""
    yield 'idle', lambda h: np.array([]), None
    yield 'prob', lambda h: np.array([4*h/np.sqrt(3), -np.pi/3]), None
    yield 'coh', lambda h: np.array([2*h, -np.pi/4]), None
    yield 'two', angles, coefficient(n,edges)
    opt = []
    for sign in (1, -1):
        val,u,v = optimize(n,edges,sign)
        opt.append((val,sign,(u,v)))
        yield ('plus' if sign==1 else 'minus'), lambda h,s=sign,t=(u,v): angles(h,s,t), val
    val,sign,shifts = min(opt)
    yield 'adaptive', lambda h: angles(h,sign,shifts), val


def eval_state(theta, E, n):
    return (state(np.array(theta)[None,:], E, n)[0] if len(theta)
            else np.full(len(E),1/np.sqrt(len(E)),complex))


def gradient(theta,E,n,t):
    y,j = system(theta,E,n,return_jac=True)
    r = y-t*np.vdot(t,y)
    return np.vdot(r,r).real, 2*(j.conj()@r).real


def propagate(n, energy, angles):
    y = np.full(2**n, 2.**(-n/2), dtype=complex)
    for gamma, beta in angles.reshape(-1, 2):
        y *= np.exp(-.5j * gamma * energy)
        rotation = np.array([[np.cos(beta/2), -1j*np.sin(beta/2)],
                             [-1j*np.sin(beta/2), np.cos(beta/2)]])
        y = y.reshape((2,)*n)
        for _ in range(n):
            # Contract the next spin and move its output axis to the back.
            y = np.tensordot(y, rotation, axes=(0, 0))
        y = y.reshape(-1)
    return y
