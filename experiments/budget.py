"""Matched Ising-angle budgets. Independent infidelity and TV searches."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from ising_drives.motifs import constants, amplitudes
from experiments.prepare_benchmark import write
from ising_drives.circuit import angles, energies, target, metrics, system, propagate

from experiments.paths import DATA
CAP = np.sqrt(11)+np.sqrt(3)


def phase_only(n, edges, h, sign=1):
    a, b, z, Z = constants(sign)[:4]
    D = amplitudes(n, edges, sign, 0., 0.)[0]
    mean = sum(w*D[tuple(sorted((i,j)))] for i,j,w in edges)/sum(w*w for _,_,w in edges)
    mat = np.array([a*z, b*Z])
    c = np.linalg.solve([mat.real, mat.imag], [-mean.real, -mean.imag])
    x = angles(h, sign)
    x[1::2] += np.array([c[0]-c[1], c[1]]) * h*h/2
    return x


def fit(n, E, t, B, starts, loss, fixed=(), signs=None):
    # All constraints and objectives refer to physical drive and mixer angles.
    dim = len(starts[0])
    signs_matrix = np.array([[1],[-1]] if dim==2 else [[1,1],[1,-1],[-1,1],[-1,-1]])
    A = np.zeros((len(signs_matrix), dim))
    A[:,::2] = signs_matrix
    cons = dict(type='ineq', fun=lambda x: B-A@x, jac=lambda x:-A)
    bounds = [(-np.pi, np.pi)]*dim
    if signs:
        for j,s in enumerate(signs):
            bounds[2*j] = (0,B) if s==1 else (-B,0)
    for j in fixed:
        bounds[j] = (starts[0][j],)*2

    def objective(x):
        y, jac = system(x,E,n,return_jac=True)
        if loss=='error':
            r = y-t*np.vdot(t,y)
            return np.vdot(r,r).real, 2*(jac.conj()@r).real
        r = abs(y)**2-t**2
        soft = np.hypot(r, smoothing/len(y))
        return .5*soft.sum(), (jac.conj()@((r/soft)*y)).real

    best, calls, success = np.inf, 0, 0
    for start in starts:
        assert np.abs(start[::2]).sum() <= B+1e-12
        x = start.copy()
        def score(x):
            return metrics(propagate(n,E,x),t)[loss]
        val = score(x)
        if val < best:
            best, chosen = val, x.copy()
        for smoothing in ([1.e-3,1.e-5,1.e-8] if loss=='tv' else [0.]):
            sol = minimize(objective,x,jac=True,bounds=bounds,constraints=[cons],
                           method='SLSQP',options=dict(ftol=1e-13 if loss=='error' else 1e-11,maxiter=180))
            calls += sol.nfev
            if abs(sol.x[::2]).sum() <= B+1e-10:
                x = sol.x
                val = score(x)
                if val < best:
                    best, chosen = val, x.copy()
        success += int(sol.success)
    return chosen, len(starts), calls, success


def polish_tv(h, n, E, t, B, x):
    # Exact score with a linear penalty outside the interaction budget.
    def fun(y):
        return metrics(propagate(n,E,y),t)['tv']+100*max(0.,abs(y[::2]).sum()-B)
    sol = minimize(fun,x,method='Nelder-Mead',bounds=[(-np.pi,np.pi)]*len(x),
                   options=dict(xatol=1.e-11,fatol=1.e-13,maxfev=2400))
    if sol.fun<fun(x) and abs(sol.x[::2]).sum()<=B+1.e-10:
        x=sol.x
    if n==3:
        from scipy.optimize import brentq
        g=brentq(lambda g:np.sin(g)*np.sqrt(1-(1+np.cos(g))**-2)-np.tanh(2*h),
                 0.,.9,xtol=1.e-15)
        x=np.zeros_like(x)
        x[:2]=[g,-np.arccos(1/(1+np.cos(g)))]
    return x,sol.nfev,int(sol.success)


def trial(item):
    g, h, extra = item
    name, n, edges = g["graph"],g["n"],g["edges"]
    E = energies(n,edges)
    t = target(E,h)
    B = CAP*h
    seed = 41900 + sum((i+1)*ord(c) for i,c in enumerate(name)) + round(h*1000)
    rng = np.random.default_rng(seed)
    rows = []
    def record(method, loss, x, starts=0, calls=0, success=0):
        polish_calls=polish_success=0
        if loss=='tv':
            x,polish_calls,polish_success=polish_tv(h,n,E,t,B,x)
        y = propagate(n,E,x)
        m = metrics(y,t)
        assert abs(x[::2]).sum() <= B+1e-10
        rows.append(dict(graph=name,h=h,method=method,objective=loss,
                         budget=B,drive=abs(x[::2]).sum(),mixer=abs(x[1::2]).sum(),
                         angles=json.dumps(x.tolist(),separators=(',',':')),
                         error=m['error'],tv=m['tv'],starts=starts,calls=calls,successes=success,
                         polish_calls=polish_calls,polish_success=polish_success))

    def sample(L, signs=None):
        x = rng.uniform(-np.pi/2,np.pi/2,2*L)
        x[::2] = rng.dirichlet(np.ones(L+1))[:L]*B
        x[::2] *= signs if signs else rng.choice([-1.,1.],L)
        return x

    univ = angles(h)
    phase = phase_only(n,edges,h)
    if extra:
        for s,method in ((1,'forward'),(-1,'mixed')):
            init = angles(h,s)
            sign = (1,s)
            init[::2] *= min(1.,B/abs(init[::2]).sum())
            starts = [init, np.array([2*h,-np.pi/4,0.,0.])]
            starts += [sample(2,sign) for _ in range(14)]
            record(method,'error',*fit(n,E,t,B,starts,'error',signs=sign))
        return rows
    record('universal','none',univ)
    record('phase','none',phase)
    one = [np.array([2*h,-np.pi/4]),np.array([4*h/np.sqrt(3),-np.pi/3])]
    one += [sample(1) for _ in range(6)]
    two = [univ,phase]+[sample(2) for _ in range(6)]
    for loss in ['error','tv']:
        record('one',loss,*fit(n,E,t,B,one,loss))
        record('two',loss,*fit(n,E,t,B,two,loss))
    for label,fixed in [('mixers',(0,2)),('drives',(1,3))]:
        starts = [x.copy() for x in two]
        for x in starts:
            x[list(fixed)] = univ[list(fixed)]
        record(label,'error',*fit(n,E,t,B,starts,'error',fixed))
    return rows


def run(folder,workers):
    graphs = json.loads((DATA/'graphs.json').read_text())
    inputs = [(g,h,False) for g in graphs if g['n']<=8 for h in [.04,.10,.20]]
    inputs += [(g,h,True) for g in graphs if g['graph'] in ('C8','star')
               for h in [.02,.04,.06,.08,.10,.125,.15,.20]]
    with ProcessPoolExecutor(workers) as pool:
        rows = [r for group in pool.map(trial,inputs) for r in group]
    assert len(rows)==1040
    folder.mkdir(exist_ok=True,parents=True)
    write(folder/'budget.csv',rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    run(args.output,args.workers)
