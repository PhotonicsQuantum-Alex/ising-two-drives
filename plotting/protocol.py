"""Two global Ising drives and the leading error on the unit ring."""
from .files import rows, save

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from .figure_style import BLACK, BLUE, RED, configure
import numpy as np




def plot():
    configure()
    fig = plt.figure(figsize=(7, 2.28))
    pulse = fig.add_axes([0, .06, .5, .82])
    pulse.set(xlim=(0, 10), ylim=(0, 5))
    pulse.axis('off')
    pulse.set_title('(a)  Physical pulse sequence', loc='left')
    pulse.annotate('', (10, 3.25), (.04, 3.25), zorder=0, arrowprops=dict(arrowstyle='->', color=BLACK))
    for idx, (center, width, label) in enumerate([
            (1, 1.6, r'$-\phi_1$'), (2.86, 1.42, r'$2ah$'),
            (4.9, 2.04, r'$\phi_1-\phi_2$'), (6.94, 1.42, r'$2bh$'),
            (8.7, 1.42, r'$\phi_2$')]):
        color = BLUE if idx % 2 else BLACK
        pulse.add_patch(Rectangle((center-width/2, 2.68), width, 1.14,
                        facecolor='white', edgecolor=color,
                        linewidth=.85, linestyle='-' if idx else '--'))
        pulse.text(center, 3.25, label, va='center', ha='center', color=color, fontsize=10)
        pulse.text(center, 4.35, 'Drive' if idx % 2 else 'Mixer', ha='center', color=color)
    pulse.text(1, 2.12, 'Optional', ha='center', color=BLACK, size=8.5)
    for row, bits in enumerate([[1, 1, 0], [1, 0, 1]]):
        x = np.arange(3)*1.04+1.68+row*4.7
        pulse.plot(x, [.94]*3, lw=1.0, color=BLACK, zorder=1)
        pulse.scatter(x, [.94]*3, s=64, c=[RED if bit else 'white' for bit in bits],
                      edgecolor=[RED if bit else BLACK for bit in bits], zorder=2)
        pulse.text(x.mean(), .08, ['Direct pair', 'Propagated pair'][row], ha='center')
    pulse.annotate('', (5.91, .94), (4.31, .94), arrowprops=dict(arrowstyle='->', color=BLACK))
    pulse.text(2.72, 1.60, r'$a\zeta_1+b\zeta_2$', ha='center', color=BLUE)
    pulse.text(7.42, 1.60, r'$(a^2+2ab)\zeta_1+b^2\zeta_2$', ha='center', color=BLUE)
    ax = fig.add_axes([.605, .24, .377, .64])
    ax.set_title(r'(b)  Ring, $n=1024$', loc='left')
    data = rows("ring_modes.csv")
    for sign, tune, color, marker, label in [
            (1, False, BLACK, 'o', 'Forward, linear'),
            (1, True, BLUE, 's', 'Forward, cubic'),
            (-1, True, RED, '^', 'Mixed signs, cubic')]:
        records = [r for r in data if int(r['sign']) == sign and int(r['cubic']) == tune]
        gate_times = np.array([float(r['h']) for r in records])
        ys = [float(r['log_loss'])/(int(r['n'])*h**6) for r,h in zip(records,gate_times)]
        limit = float(records[0]['limit'])
        ax.axhline(limit, color=color, ls=':', lw=.85)
        ax.plot(np.log2(gate_times), ys, color=color, marker=marker, markevery=4,
                ls='-' if sign > 0 else '--',
                mfc='white', ms=3.4, label=label, lw=1.1)
    ax.set(xticks=[-4, -6, -8, -10], xticklabels=[r'$2^{-%s}$'%v for v in [4, 6, 8, 10]],
           yticks=[0, 10, 20, 30, 40], ylim=(0, 40), xlabel=r'Imaginary time $h$', ylabel=r'$-\log \mathcal{F}/(nh^6)$')
    ax.legend(loc='center left', frameon=False, fontsize=8.5, handletextpad=.5, labelspacing=.25)
    save(fig, "two_drives")


if __name__ == '__main__':
    plot()
