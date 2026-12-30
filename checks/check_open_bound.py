"""Physical test of the open-chain harmonic bound, with no covariance matrix input."""
import numpy as np
from ising_drives.circuit import eval_state, energies, target, angles, metrics


def occupations(n,E,h,y):
    # f_j = prod_{l<j} X_l (Z_j-iY_j)/2. L_j=e^{-hH} f_j e^{hH}.
    idx = np.arange(len(y))
    t = np.exp(-h*E)
    r = y/t
    out = []
    for j in range(n):
        flip = idx ^ (1 << j)
        v = (1-2*((idx >> j) & 1))*(r-r[flip])/2
        out.append(np.linalg.norm(t*v[idx ^ ((1<<j)-1)])**2)
    return np.array(out)


def harmonics(theta,h):
    g,r,G,R = theta
    z,Z = np.exp(2j*np.array([r+R,R]))
    A,B = np.sin(g)*np.cos(G),np.cos(g)*np.sin(G)
    J,Q = np.sin(g)*np.sin(G),np.cos(g)*np.cos(G)
    p,t = A*z+B*Z,np.tanh(2*h)
    d0 = -1j*p+t*(Q-J*z*Z.conjugate())
    d1 = -J*(z-Z)+1j*t*(A+B-p)
    d2 = -t*J*(1-Z)*(1-z*Z.conjugate())
    return np.array([d0+d2/4,d1/2,d2/4])


def check():
    rng = np.random.default_rng(12729)
    worst, count = 0.,0
    for n in [7,8,9,10,11,12]:
        E = energies(n,[(i,i+1,1.) for i in range(n-1)])
        for j in range(24):
            h = rng.uniform(.01,.35)
            theta = angles(h) if j%4==0 else rng.uniform(-5.,5.,4)
            y = eval_state(theta,E,n)
            occ = occupations(n,E,h,y)
            predicted = np.cosh(2*h)**2*np.linalg.norm(harmonics(theta,h))**2/2
            worst = max(worst,np.max(abs(occ[3:-3]-predicted)))
            bound = occ.sum()/(2*np.exp(4*h))
            loss = -2*np.log(abs(np.vdot(target(E,h),y)))
            assert (n-6)*predicted/(2*np.exp(4*h)) <= bound+1.e-12
            assert bound <= loss+1.e-12
            count += 1
    print(count,'open-chain bounds checked, worst absolute bulk discrepancy',worst)
    assert worst < 1.e-12


if __name__=='__main__':
    check()
