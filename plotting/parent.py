"""Figure: two preparation targets can prefer opposite drive signs."""
import matplotlib.pyplot as plt
import numpy as np

from .figure_style import BLUE, RED, configure
from .files import rows, save

configure()
data = {(r['graph'], int(r['sign']), float(r['h'])): r
        for r in rows('parent.csv') if r['mixers'] == 'fixed'}


def difference(graph, h, key):
    return float(data[graph, 1, h][key])-float(data[graph, -1, h][key])


fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.1, 2.45))
for ax, title in zip((a, b, c), ('(a)  Open chain', '(b)  Local energy', '(c)  Eight spins')):
    ax.set_title(title, loc='left')
    ax.axhline(0, color='0.25', lw=.6)
    ax.tick_params(which='minor', left=False, bottom=False)
for i, (col, mark, lab, key) in enumerate(((BLUE, 'o', 'Log loss', 'scaled_log_loss'),
                                           (RED, 's', 'Energy', 'scaled_energy'))):
    x = sorted(h for g, sign, h in data if g == 'triangle8' and sign == 1)
    c.plot(x, [difference('triangle8', h, key) for h in x], marker=mark, color=col, label=lab)
    g = f'W({i+2})'
    x = sorted(h for name, sign, h in data if name == g and sign == 1)
    b.plot(x, [difference(g, h, 'scaled_energy') for h in x], marker=mark,
           color=col, label=f'$d={i+3}$')
    b.axhline(difference(g, x[0], 'M6_n'), color=col, ls=':', lw=.9)
scaling = rows('path_scaling.csv')
limits = sorted({(float(r['ell']),float(r['limit'])) for r in scaling})
a.plot(*zip(*limits), color='0.3', lw=1, label='Limit')
for h, color, mark in [(.10,RED,'o'),(.06,BLUE,'s'),(.02,'black','^')]:
    points = [r for r in scaling if float(r['h']) == h]
    n = np.array([int(r['n']) for r in points])
    loss = -np.log([float(r['fidelity']) for r in points])
    a.plot(n*h**6, loss, color=color, marker=mark, mfc='none', ls='none',
           ms=5, label=f'$h={h:.2f}$')
a.set(xlabel=r'$nh^6$', ylabel=r'$-\log \mathcal{F}$', ylim=(-.03,1.08))
for ax in (b, c):
    ax.set(xlabel='$h$', ylabel=r'Difference / $(nh^6)$')
for ax in (a, b, c):
    ax.legend(frameon=False, fontsize=8.5, loc=("upper left" if ax == a else "lower left" if ax == b else "center left"))
fig.tight_layout(pad=.5)
save(fig,'parent')
