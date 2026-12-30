"""Numerical global check of each bounded one-drive fidelity fit by subdivision."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
from experiments.paths import read
from experiments.budget import CAP, DATA
from experiments.prepare_benchmark import write
from ising_drives.circuit import energies, target

TOL = 1.e-10


def walsh(x):
    x=x.copy()
    dim=x.shape[-1]
    for i in range(dim.bit_length()-1):
        v=x.reshape(-1,2,2**i)
        a,b=v[:,0],v[:,1]
        a[:],b[:]=a+b,a-b
    return x/np.sqrt(dim)


def check(item):
    g, row=item
    h=float(row['h'])
    upper=float(row['error'])
    n=g['n']
    E=energies(n,g['edges'])
    t=walsh(target(E,h))
    a=np.sqrt(np.mean(E**2))/2
    b=np.sqrt(np.mean(E**4))/4
    k=np.array([i.bit_count() for i in range(2**n)])
    B=CAP*h
    total=0
    x,y=np.array([B/2]),np.array([0.])
    u,v=B/2,np.pi/2
    lower=1.
    for level in range(40):
        total+=len(x)
        w=np.exp(-.5j*x[:,None]*E)/np.sqrt(len(E))
        mix=np.exp(1j*y[:,None]*k)
        psi=walsh(w)*mix
        dg=walsh(w*(-.5j*E))*mix
        db=psi*(1j*k)
        r=psi-(psi@t)[:,None]*t
        norm=np.linalg.norm(r,axis=1)
        slope=lambda z:abs(np.sum(r.conj()*z,axis=1).real)/np.maximum(norm,1e-100)
        rem=.5*(b*u**2+2*n*a*u*v+n*n*a*(x+u)*v**2)
        L=np.maximum(0,norm-slope(dg)*u-slope(db)*v-rem-1.e-12)**2
        keep=L<upper-TOL
        lower=min(lower,L[~keep].min(initial=1.))
        if not keep.any():
            assert upper-TOL<=lower<=upper+1.e-12
            return dict(graph=g['graph'],h=h,lower=lower,upper=upper,boxes=total,levels=level+1)
        if norm.min()**2<upper-TOL:
            raise ValueError((g['graph'],h,upper,norm.min()**2))
        u,v=u/2,v/2
        x=(x[keep,None]+np.array([-u,-u,u,u])).ravel()
        y=(y[keep,None]+np.array([-v,v,-v,v])).ravel()
        if len(x)>10000:
            raise RuntimeError((g['graph'],h,level,len(x)))
    raise RuntimeError('subdivision depth exceeded')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--input',type=Path,default=DATA)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    G={g['graph']:g for g in json.loads((DATA/'graphs.json').read_text())}
    jobs=[(G[r['graph']],r) for r in read(args.input,'budget.csv')
          if r['method']=='one' and r['objective']=='error']
    with ProcessPoolExecutor(args.workers) as pool:
        results=list(pool.map(check,jobs))
    assert len(results)==126
    args.output.mkdir(parents=True,exist_ok=True)
    write(args.output/'one_box.csv',results)
    print(len(results), 'cases, maximum width',max(r['upper']-r['lower'] for r in results))
