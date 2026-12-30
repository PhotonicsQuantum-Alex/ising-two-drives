"""Control errors, exact Pauli-channel propagation and local parent checks."""
from itertools import product
from pathlib import Path
import argparse
import numpy as np
from scipy.linalg import eigvalsh
from experiments.prepare_benchmark import write
from experiments.paths import DATA
from ising_drives.circuit import angles, energies, target, eval_state, metrics


def hparent(n, edges, h):
    idx = np.arange(1<<n)
    E = energies(n,edges)
    P = np.zeros((len(idx),len(idx)))
    for j in range(n):
        flip = idx ^ (1<<j)
        f = h*(E-E[flip])
        P[idx,idx] += .5*(1+np.tanh(f))
        P[idx,flip] -= .5/np.cosh(f)
    alpha = max(sum(np.tanh(2*h*abs(w)) for u,v,w in edges if j in (u,v))
                for j in range(n))
    return P,1-alpha


def controls(n, edges, h, trials):
    E = energies(n,edges)
    t = target(E,h)
    theta = angles(h)
    P,gap = hparent(n,edges,h)
    assert np.linalg.norm(P@t)<1e-12
    exact = eigvalsh(P,subset_by_index=[1,1])[0]
    assert exact >= gap-1.e-12
    idx = np.arange(1<<n)
    z = 1-2*((idx[:,None] >> np.arange(n))&1)
    bonds = np.array([w*z[:,i]*z[:,j] for i,j,w in edges])
    rng = np.random.default_rng(3600+n)
    for model,sigma in [('ideal',0),('over',.01),('under',-.01),('drive',.001),
                        ('mixer',.001),('spatial',.001),('coupling',.01),
                        ('scaled',1),('joint',1)]:
        reps = 1 if model in ('ideal','over','under') else trials
        for run in range(reps):
            output = np.full(len(E),1/np.sqrt(len(E)),complex)
            energy = E
            if model in ('coupling','joint'):
                energy = (1+.01*rng.normal(size=len(edges)))@bonds
            for g,m in theta.reshape(2,2):
                if model in ('over','under'):
                    g *= 1+sigma
                if model in ('drive','joint','scaled'):
                    g += (h**3 if model=='scaled' else .001)*rng.normal()
                output *= np.exp(-.5j*g*energy)
                if model in ('mixer','scaled'):
                    m += (h*h if model=='scaled' else .001)*rng.normal()
                for i in range(n):
                    b = m+(.001*rng.normal() if model in ('spatial','joint') else 0.)
                    output = np.cos(b/2)*output-1j*np.sin(b/2)*output[idx ^ (1<<i)]
            vals = metrics(output,t)
            parent = np.vdot(output,P@output).real
            assert gap<=0 or vals['error']*gap <= parent+1.e-12
            if model=='ideal':
                np.testing.assert_allclose(output,eval_state(theta,E,n),atol=1e-13)
            yield dict(model=model,sigma=sigma,run=run,**vals,energy=parent,
                       gap=exact,bound_gap=gap,certificate=parent/gap if gap>0 else '')


def depolarize(rho, pair, p):
    # Average over all 16 Paulis on the edge, including identity.
    indices = np.arange(len(rho))
    y = rho.copy()
    for j in pair:
        flip = indices ^ (1<<j)
        y = (y+y[flip][:,flip])/2
        y[((indices[:,None]^indices[None,:]) & (1<<j))!=0] = 0
    return (1-p)*rho+p*y


def channels(n,edges,h):
    E = energies(n,edges)
    t = target(E,h)
    idx = np.arange(len(t))
    z = 1-2*((idx[:,None] >> np.arange(n))&1)
    dist = ((n-z@z.T)//2)
    P,gap = hparent(n,edges,h)
    for label,x in [('two',angles(h)),('coh',[2*h,-np.pi/4])]:
        for p,q in [(0.,0.),(0.,1.e-5),(1.e-5,0.),(1.e-4,0.),(1.e-3,0.),(1.e-4,1.e-5)]:
            rho = np.ones((len(t),len(t)),complex)/len(t)
            for g,m in np.asarray(x).reshape(-1,2):
                for i,j,w in edges:
                    u = np.exp(-.5j*g*w*z[:,i]*z[:,j])
                    rho = u[:,None]*rho*u.conj()
                    if p:
                        rho = depolarize(rho,(i,j),p)
                for j in range(n):
                    f = idx ^ (1<<j)
                    c,s = np.cos(m/2),-1j*np.sin(m/2)
                    rho = c*rho+s*rho[f]
                    rho = c*rho-s*rho[:,f]
                rho *= (1-2*q)**dist
            err = 1-np.vdot(t,rho@t).real
            assert abs(np.trace(rho)-1)<1.e-12
            if not (p or q):
                assert abs(err-metrics(eval_state(x,E,n),t)['error'])<1.e-12
            cert = np.sum(P*rho.T).real
            assert err*gap<=cert+1.e-12
            yield dict(method=label,depol=p,phase_flip=q,error=err,energy=cert,
                       certificate=cert/gap if gap>0 else '')


def run(out):
    out.mkdir(exist_ok=True,parents=True)
    data,channels_data=[],[]
    for name,n,edges in [('P6',6,[(i,i+1,1.) for i in range(5)]),
                         ('C8',8,[(i,(i+1)%8,1.) for i in range(8)]),
                         ('star',4,[(0,i,1.) for i in range(1,4)])]:
        for h in (.01,.02,.04,.06,.08,.10,.125,.15,.20):
            data.extend(dict(graph=name,h=h,**row) for row in controls(n,edges,h,128))
            if n<=6:
                channels_data.extend(dict(graph=name,h=h,**row) for row in channels(n,edges,h))
    write(out/'controls.csv',data)
    write(out/'channels.csv',channels_data)
    print(len(data),'control tests and',len(channels_data),'mixed states')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DATA)
    run(parser.parse_args().output)
