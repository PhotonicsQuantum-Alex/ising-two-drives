"""Numerical cross-checks for matched schedules and one-drive brackets."""
import json
import numpy as np
from experiments.paths import read
from experiments.budget import DATA, CAP, phase_only
from ising_drives.motifs import optimize
from ising_drives.circuit import energies, angles, target, metrics
from ising_drives.circuit import propagate


def audit():
    G={g['graph']:g for g in json.loads((DATA/'graphs.json').read_text())}
    rows=read(DATA,'budget.csv')
    tab={(r['graph'],float(r['h']),r['method'],r['objective']):r for r in rows}
    assert len(tab)==len(rows)==1040
    for (name,h,m,k),r in tab.items():
        n=G[name]['n']
        E=energies(n,G[name]['edges'])
        x=np.array(json.loads(r['angles']))
        assert abs(x[::2]).sum()<=CAP*h+1.e-10
        if m=='phase':
            np.testing.assert_allclose(x,phase_only(n,G[name]['edges'],h),atol=1e-12)
        # Original simulator uses spin zero as the least significant bit.
        from ising_drives.circuit import system
        v=system(x,E,n,return_jac=True)[0]
        M=metrics(v,target(E,h))
        for key in ('error','tv'):
            assert abs(M[key]-float(r[key]))<1e-12
    for s in (1,-1):
        for name in ('P3','star','C8','triangle8','weighted2','dense6'):
            g=G[name]
            n,edges=g['n'],g['edges']
            E=energies(n,edges)
            h=2.**-12
            x=phase_only(n,edges,h,s)
            loss=metrics(propagate(n,E,x),target(E,h))['error']/h**6
            np.testing.assert_allclose(loss,optimize(n,edges,s)[0],rtol=.006,atol=.001)
    boxes=read(DATA,'one_box.csv')
    assert len(boxes)==126
    for r in boxes:
        g,h=r['graph'],float(r['h'])
        assert float(r['upper'])==float(tab[g,h,'one','error']['error'])
        assert float(r['upper'])-float(r['lower'])<=1.e-10+1.e-15
        assert float(r['lower'])>float(tab[g,h,'two','error']['error'])
    print('Validated',len(rows),'schedules and',len(boxes),'one-drive numerical brackets')
    return tab


if __name__ == "__main__":
    audit()
