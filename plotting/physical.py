"""Path transfer contraction, local Pauli signals and matched-control figures."""
import numpy as np
from .files import rows, save
from .plot_results import axes, series, time_axis, BLUE, BLACK, RED, GREY


def physical():
    fig,(a,b,c)=axes(1,3,2.38)
    a.set_title('(a)  Path fidelity',loc='left')
    data = rows("path_fidelity.csv")
    for L,col,m in [(0,BLACK,'s'),(1,RED,'^'),(2,BLUE,'o')]:
        points = [r for r in data if int(r['drives']) == L]
        ns = [int(r['n']) for r in points]
        y = [float(r['fidelity']) for r in points]
        series(a,ns,y,col,m,f'$L={L}$',markevery=5)
    a.set(xscale='log',xlabel='Path length '+r'$n$',ylabel='Fidelity',ylim=(-.04,1.05),
          xticks=[10,1000,100000,10000000])
    a.legend(loc='lower left',fontsize=8.5)
    data = rows("observables.csv")
    hs = np.array(sorted({float(r['h']) for r in data}))
    signals = {(r['sites'], int(r['drives']), int(r['sign']), float(r['h'])):
               complex(float(r['delta_z']), float(r['delta_y'])) for r in data}
    b.set_title('(b)  Path correlations',loc='left')
    for L,r,color,m in [(1,2,BLACK,'s'),(2,2,BLUE,'o'),(2,3,RED,'^')]:
        y = [abs(signals[f'0-{r}', L, 1, h]) for h in hs]
        series(b,hs,y,color,m,fr'$L={L},\,r={r}$')
        print('path',L,r,y[0],y[-1])
    b.set(yscale='log',ylabel=r'$S_Q$')
    b.minorticks_off()
    time_axis(b,[.005,.01,.02,.04,.08],True)
    b.set_ylim(2e-9, .45)
    b.legend(loc='upper left',fontsize=8.5,handlelength=1.)
    c.set_title('(c)  Phase quadrature',loc='left')
    for sign,col,m in [(1,BLUE,'s'),(-1,RED,'^')]:
        for j, sites in enumerate(['0-3', '1-2-3-0']):
            ys = [signals[sites,2,sign,h].imag/h**3 for h in hs]
            series(c,hs,ys,col,m,['Path','Star'][j]+[' +',' −'][sign<0],ls=['-','--'][j])
    c.set(ylabel=r'$\Delta\langle Z\cdots Y\rangle/h^3$',ylim=(-9,15),yticks=[-6,0,6,12])
    time_axis(c,[0,.02,.04,.06,.08])
    c.legend(loc='center',fontsize=8.5,ncol=2,columnspacing=.5,handlelength=1.1,
             bbox_to_anchor=(.5,.41))
    save(fig,'physical')


def comparison():
    tab = {(r["graph"],float(r["h"]),r["method"],r["objective"]):r for r in rows("budget.csv")}
    gs=sorted({g for g,h,m,k in tab if m=='one'})
    fig,(a,b,c)=axes(1,3,2.34)
    hs=[.04,.10,.20]
    for ax,title,k in [(a,'(a)  Infidelity','error'),(b,'(b)  Total variation','tv')]:
        ax.set_title(title,loc='left')
        ax.axhline(1,ls=':',color=GREY,lw=.8)
        for m,o,col,mark,label in [('universal','none',BLACK,'s','Universal pair'),('two',k,BLUE,'o','Fitted pair')]:
            ratio=np.array([[float(tab[g,h,'one',k][k])/float(tab[g,h,m,o][k])
                             for g in gs if k!='tv' or g!='P3'] for h in hs])
            q1,mid,q3=np.quantile(ratio,[.25,.5,.75],axis=1)
            print(k,m,mid,(ratio>1).sum(axis=1))
            ax.fill_between(hs,q1,q3,color=col,alpha=.12,lw=0)
            series(ax,hs,mid,col,mark,label)
        ax.set(yscale='log',ylabel=(r'$\mathcal{E}_1/\mathcal{E}_2$' if k=='error' else r'$\mathrm{TV}_1/\mathrm{TV}_2$'),xlim=(.025,.215))
        ax.legend(loc='upper right',fontsize=8.5)
        time_axis(ax,hs)
    c.set_title('(c)  Ring, common cap',loc='left')
    hs=sorted({h for g,h,m,k in tab if m=='mixed'})
    for m,col,mark,label in [('forward',BLUE,'s','Forward'),('mixed',RED,'^','Mixed signs')]:
        y=[-np.log1p(-float(tab['C8',h,m,'error']['error']))/(8*h**6) for h in hs]
        series(c,hs,y,col,mark,label)
    c.set(yscale='log',ylabel=r'$-\log\mathcal{F}/(8h^6)$')
    c.legend(loc='upper right',fontsize=8.5,handlelength=1.)
    time_axis(c,[.02,.06,.1,.15,.2])
    save(fig,'budget')


if __name__=='__main__':
    physical()
    comparison()
