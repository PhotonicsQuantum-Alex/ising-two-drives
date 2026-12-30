"""Transfer matrix and Pauli observables."""
from itertools import product
import numpy as np


def path_fidelity(n,h,x):
    """Transfer along space. A column contains the spin before and after each layer."""
    z=np.array(list(product([-1,1],repeat=len(x)//2+1))).T
    site=np.ones(z.shape[1],complex)/2
    bond=np.exp(-h*np.outer(z[-1],z[-1]))/np.sqrt(np.cosh(2*h))
    for j,(g,b) in enumerate(x.reshape(-1,2)):
        site*=np.where(z[j]==z[j+1],np.cos(b/2),-1j*np.sin(b/2))
        bond=bond*np.exp(-.5j*g*np.outer(z[j],z[j]))
    return abs(site@np.linalg.matrix_power(bond*site,n-1)@np.ones(len(site)))**2


def signal(y,t,Q):
    """Real part is delta Z...Z and imaginary part is delta Z...Y."""
    i=np.arange(len(y))
    signs=np.prod([1-2*((i>>j)&1) for j in Q],axis=0)
    zz=signs@(abs(y)**2-abs(t)**2)
    zy=np.vdot(y[i^(1<<Q[-1])],1j*signs*y).real
    return zz+1j*zy
