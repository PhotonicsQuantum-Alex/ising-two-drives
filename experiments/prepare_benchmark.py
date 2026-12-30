"""Regenerate the high-temperature study from graph seeds and physical gate angles."""
from collections import defaultdict
import csv
from itertools import combinations, product
from pathlib import Path
import time
import json
import argparse

import networkx as nx
import numpy as np
from scipy.optimize import minimize
from mpmath import mp

from ising_drives.circuit import angles, energies, target, metrics, eval_state, rules, gradient
from experiments.baselines import design, trial, three_drives
from ising_drives.motifs import optimize

from experiments.paths import DATA
HS = [.01, .02, .04, .06, .08, .10, .125, .15, .20, .25, .30]


def write(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def graphs():
    """Simple open grids. All random supports and weights are archived too."""
    def lattice(r, c, diagonal=False):
        g = nx.grid_2d_graph(r, c)
        if diagonal:
            g.add_edges_from(((i,j),(i+1,j+1)) for i in range(r-1) for j in range(c-1))
        return nx.convert_node_labels_to_integers(g, ordering='sorted')
    cases = [('P3', nx.path_graph(3)), ('star', nx.star_graph(3))]
    for n in (6, 8, 12, 16):
        cases.extend([(f'P{n}', nx.path_graph(n)), (f'C{n}', nx.cycle_graph(n))])
    for r, c in [(2, 4), (3, 4), (4, 4)]:
        for d, name in enumerate(['square', 'triangle']):
            cases.append((name+str(r*c), lattice(r, c, d)))
    for name, g in cases:
        yield name, len(g), [(i, j, 1.) for i, j in sorted(g.edges())]
    for seed in range(8):
        rng = np.random.default_rng(7300+seed)
        g = nx.random_regular_graph(3, 8, seed=7300+seed)
        assert nx.is_connected(g)
        e = sorted(tuple(sorted(ij)) for ij in g.edges)
        signs = rng.choice([-1., 1.], size=len(e))
        cont = rng.uniform(.25, 1., size=len(e))*signs
        for label, w in [('regular', np.ones(len(e))), ('signed', signs), ('weighted', cont)]:
            yield f'{label}{seed}', 8, [(i,j,float(t)) for (i,j),t in zip(e,w)]
        tree = nx.random_labeled_tree(8, seed=7500+seed)
        yield f'tree{seed}', 8, [(i,j,1.) for i,j in sorted(tree.edges)]
    for n in (6, 8, 12):
        yield f'dense{n}', n, [(i,j,1/np.sqrt(n-1)) for i,j in combinations(range(n),2)]


def schedule(edges):
    used = defaultdict(set)
    for i,j,_ in sorted(edges):
        c = 0
        while c in used[i] or c in used[j]:
            c += 1
        used[i].add(c)
        used[j].add(c)
    return 1+max(max(s) for s in used.values())


def resources(theta, edges):
    L = len(theta)//2
    return dict(drives=L, zz=L*len(edges), depth=L*(schedule(edges)+1),
                drive=sum(abs(theta[::2])), mixer=sum(abs(theta[1::2])),
                angles=json.dumps(list(theta), separators=(',',':')))


def oracle(starts,E,n,t,budget):
    # Exact gradient, linear inequalities for the drive L1 ball.
    L = len(starts[0])//2
    jac = np.zeros((2**L,2*L))
    jac[:,::2] = -np.array(list(product((-1,1), repeat=L)))
    cons = dict(type='ineq', fun=lambda x: budget+jac@x, jac=lambda x: jac)
    best = np.inf
    calls = successes = 0
    for init in starts:
        x = init.copy()
        x[::2] *= min(1., budget/abs(x[::2]).sum())
        initial = gradient(x,E,n,t)[0]
        calls += 1
        if initial < best:
            best, chosen = initial, x.copy()
        opt = minimize(gradient, x, args=(E,n,t), jac=True, method='SLSQP',
                       constraints=[cons], bounds=[(-np.pi,np.pi)]*len(x),
                       options=dict(ftol=1e-13,maxiter=180))
        calls += opt.nfev
        successes += int(opt.success)
        if opt.fun < best and abs(opt.x[::2]).sum() <= budget+1e-10:
            best, chosen = opt.fun, opt.x.copy()
    assert abs(metrics(eval_state(chosen,E,n),t)['error']-best)<1e-12
    return chosen,calls,successes


def compare(name,n,edges,h,E,t):
    # Structural budget is fixed by the positive, untuned two-drive protocol.
    budget = abs(angles(h)[::2]).sum()
    rows = []
    def record(label, x, elapsed, speed=None, calls=0, attempts=0, success=0):
        y = eval_state(x,E,n)
        row = dict(graph=name,n=n,h=h,method=label,budget=budget,
                   **resources(x,edges),**metrics(y,t),seconds=elapsed,
                   calls=calls,starts=attempts,successes=success,
                   speed=speed if speed is not None else '',shots=0)
        rows.append(row)
    init = {}
    for label,func,_ in rules(n,edges):
        start = time.perf_counter()
        if label=='adaptive':
            _,sign,shift=min((c,s,(u,v)) for s in (1,-1)
                             for c,u,v in [optimize(n,edges,s)])
            # The budget is total absolute drive angle.  The adaptive branch must
            # obey the same constraint as the structural positive protocol.
            candidate = angles(h, sign, shift)
            if abs(candidate[::2]).sum() > budget + 1e-12:
                ratio = budget/abs(candidate[::2]).sum()
                candidate[::2] *= ratio
            x = candidate
        else:
            x = func(h)
        init[label] = x
        if label not in ('plus','minus'):
            record(label, x, time.perf_counter()-start,
                   np.linalg.norm((func(h+1.e-6)-func(h-1.e-6))/2.e-6))
    start = time.perf_counter()
    g,m,_ = three_drives(1)
    record('three', np.column_stack([h*g[1:],m[1:]]).ravel(), time.perf_counter()-start,
           np.linalg.norm(g))
    for label,starts in [
        ('fit1',[init['coh'], init['prob'],np.array([-2*h,np.pi/4])]),
        ('fit2',[init['two'],init['plus'],init['minus'],np.array([2*h,-.4,-h,.9]),
                 np.array([h,.9,3*h,-1.2])])]:
        start = time.perf_counter()
        x,calls,ok = oracle(starts,E,n,t,budget)
        record(label,x,time.perf_counter()-start,calls=calls,attempts=len(starts),success=ok)
        if label=='fit2':
            start = time.perf_counter()
            extra = np.insert(x,2,[0.,0.])
            mix = np.insert(init['two'],0,[0.,0.])
            init3 = np.column_stack([h*g[1:],m[1:]]).ravel()
            y,calls,ok = oracle([extra,mix,init3],E,n,t,budget)
            record('fit3',y,time.perf_counter()-start,calls=calls,attempts=3,success=ok)
    for label in ['minnorm','lift','min_cap','lift_cap']:
        start = time.perf_counter()
        x = np.sqrt(h) if not label.endswith('_cap') else budget/2
        vel = trial(E,x,h)[-1]
        if label.startswith('lift'):
            vel[-1] = -vel[1]/2
        record(label, np.array([x,0,-x,0])+h*vel,time.perf_counter()-start,
               np.linalg.norm(vel))
    if len(edges)==n-1:
        start = time.perf_counter()
        tree = nx.Graph()
        tree.add_weighted_edges_from(edges)
        y = np.full(2**n,2.**(-n/2))
        states = np.arange(len(y))
        ready = defaultdict(int)
        for i,j in nx.bfs_edges(tree,0,sort_neighbors=sorted):
            ready[i] = ready[j] = 1+max(ready[i],ready[j])
            alpha = np.arcsin(np.tanh(2*h*tree[i][j]['weight']))
            zi_zj = 1-2*(((states >> i) ^ (states >> j)) & 1)
            y = np.cos(alpha/2)*y - np.sin(alpha/2)*zi_zj*y[states ^ (1<<j)]
        assert np.linalg.norm(y-t)<1.e-12
        rows.append(dict(graph=name,n=n,h=h,method='tree_exact',budget=budget,
                         drives='',zz=n-1,depth=3*max(ready.values()),
                         drive='',mixer='',angles='',**metrics(y,t),
                         seconds=time.perf_counter()-start,calls=0,starts=0,successes=0,
                         speed='',shots=0))
    if all(abs(w)==1 for _,_,w in edges):
        start = time.perf_counter()
        d = max(sum(i in (a,b) for a,b,_ in edges) for i in range(n))
        with mp.workdps(70):
            gates = np.asarray(design(range(1,d+1))[1],float)
        record('loop', np.column_stack([gates[:,0],h*gates[:,1]]).ravel(),
               time.perf_counter()-start,np.linalg.norm(gates[:,1]))
    return rows


def run(folder):
    folder.mkdir(exist_ok=True,parents=True)
    rows, costs, graph_rows = [],[],[]
    for name,n,edges in graphs():
        graph_rows.append(dict(graph=name,n=n,edges=edges))
        E = energies(n,edges)
        d = max(sum(i in (a,b) for a,b,_ in edges) for i in range(n))
        methods = list(rules(n,edges))
        for h in HS:
            t = target(E,h)
            for method,func,C in methods:
                x = func(h)
                vals = metrics(eval_state(x,E,n),t)
                rate = -np.log1p(-vals['error'])/(n*h**6)
                rows.append(dict(graph=name,n=n,degree=d,S=np.mean(E**2),h=h,method=method,
                                 **vals,rate=rate,C6_per_site='' if C is None else C/n))
            if n<=8 and h in (.04,.10,.20):
                costs.extend(compare(name,n,edges,h,E,t))
        print(name,len(rows),len(costs),flush=True)
    (folder/'graphs.json').write_text(json.dumps(graph_rows,indent=1)+'\n')
    write(folder/'temperature.csv',rows)
    write(folder/'cost.csv',costs)
    for row in costs:
        if row['method']=='fit2':
            straight = next(r for r in costs if r['method']=='two' and
                            r['graph']==row['graph'] and r['h']==row['h'])
            assert row['error'] <= straight['error']+1.e-13
    for row in rows:
        if row['graph']=='P3' and row['h']==.01:
            if row['method']=='prob':
                assert abs(row['error']/.01**2-2/3)<.001
            if row['method']=='coh':
                assert abs(row['error']/.01**4-2)<.002


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DATA)
    run(parser.parse_args().output)
