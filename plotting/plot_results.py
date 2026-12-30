"""Regenerate state-vector and mixed-state figures for the article and supplement."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from .files import rows as load_rows, save
from .figure_style import BLACK, BLUE, RED, GREEN, GREY, COLORS, configure

configure()


def axes(rows, cols, height):
    fig, ax = plt.subplots(rows, cols, figsize=(7, height), layout="constrained")
    fig.get_layout_engine().set(w_pad=.045, h_pad=.045, wspace=.045, hspace=.08)
    for a in ax.flat:
        a.set_axisbelow(True)
    return fig, ax


def series(ax, x, y, color, marker, label, **kw):
    kw.setdefault("ls", {BLACK: "-.", RED: "--", GREEN: ":", BLUE: "-"}[color])
    ax.plot(x, y, marker=marker, ms=3.7, lw=1, mew=.8, mfc="white",
            color=color, label=label, **kw)


def time_axis(ax, ticks, log=False):
    if log:
        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticks(ticks, [f"{x:g}" for x in ticks])
    ax.set_xlabel(r"Imaginary time $h$")


def sampler():
    fig, (a, b, c) = axes(1, 3, 2.32)
    data = load_rows("sampler.csv")
    hs, signals, losses, optimum, leading = (
        np.array([float(row[key]) for row in data])
        for key in ("h", "phase", "error", "optimum", "leading"))
    basis = [r for r in load_rows("probabilities.csv") if float(r["h"]) == .20]
    basis.sort(key=lambda r: r["bits"])
    a.set_title("(a)  Basis probabilities", loc="left")
    a.bar(range(8), [float(r["target"]) for r in basis], color="#c8d7ee",edgecolor=BLUE,lw=.65, width=.72, label="Gibbs target")
    a.plot(range(8), [float(r["sampler"]) for r in basis], "o", ms=4, color=RED, mfc="white", mew=1.1,
           label="Exact sampler")
    a.set_xticks(range(8), [f"{i:03b}" for i in range(8)], rotation=50)
    a.set(ylabel="Probability", xlabel=r"Bit string at $h=0.20$", ylim=(0,.44))
    a.legend(loc="upper left")
    b.set_title("(b)  Phase signal", loc="left")
    # target expectation is zero; tick at 0 retained
    series(b, hs, signals, RED, "o", "Exact sampler")
    b.plot(hs, leading, "--", color=BLACK, lw=1, label=r"$-2h/\sqrt{3}$")
    b.set(ylabel=r"$\langle Z_1Y_2\rangle$", ylim=(-.247,.018))
    time_axis(b, [0,.05,.10,.15,.20])
    b.legend(loc="lower left")
    c.set_title("(c)  Coherent error", loc="left")
    c.set_yscale("log")
    series(c, hs, losses, RED, "o", "Exact sampler")
    series(c, hs, optimum, BLACK, "s", "Fidelity optimum")
    c.set(ylabel="Infidelity", ylim=(8e-9,.8))
    c.legend(loc="upper left")
    time_axis(c, [.01,.02,.05,.1,.2], True)
    save(fig, "sampling")


def temp_data():
    rows = load_rows("temperature.csv")
    data = {(r["graph"], float(r["h"]), r["method"]): r for r in rows}
    hs = sorted({h for g,h,m in data})
    gs = sorted({g for g,h,m in data})
    assert len(data) == len(rows) == 51*11*7
    small = [g for g in gs if int(data[g,hs[0],"two"]["n"]) <= 8]
    assert len(small) == 42

    def mat(method, key="error", graphs=small):
        return np.array([[float(data[g,h,method][key]) for h in hs] for g in graphs])
    return np.array(hs), mat


def geometry(hs, mat):
    regular = {(int(r["degree"]), int(r["sign"])): np.array([float(r["C6_n"]), float(r["M6_n"])])
               for r in load_rows("regular.csv")}
    fig, ax = axes(1, 3, 2.32)
    for i, (a, graph, title) in enumerate(zip(ax, ["C8", "star"],
                                            ["(a)  Eight-spin ring", "(b)  Four-spin star"])):
        a.set_title(title, loc="left")
        for method, color, mark, label in (("plus",BLUE,"s","Forward"),("minus",RED,"^","Mixed signs")):
            y = mat(method,"rate",[graph])[0,:6]
            ref = mat(method,"C6_per_site",[graph])[0,0]
            a.axhline(ref, lw=1.1, ls=":", color=color)
            series(a, hs[:6], y, color, mark, f"{label.split()[0]} ({ref:.2f})")
            print(graph, method, ref, y)
        a.set(ylabel=r"$-\log \mathcal{F}/(nh^6)$", xlim=(0,.104), ylim=(2,32))
        time_axis(a,[0,.02,.04,.06,.08,.1])
        a.legend(loc="upper left")
        icon = a.inset_axes([.62,.72,.18,.25])
        if not i:
            z = np.exp(1j*np.arange(9)*np.pi/4)
        else:
            z = np.array([0j, 1j, 0j, -.866-.5j, 0j, .866-.5j])
        icon.plot(z.real,z.imag,"o-",ms=4.3,mfc=BLACK,mec="white",mew=.45,lw=1.2,color=BLACK)
        icon.set(xlim=(-1.3,1.3),ylim=(-1.3,1.3),aspect="equal")
        icon.axis("off")
    a = ax[2]
    d = np.arange(2, 7)
    values = np.array([regular[k, 1]-regular[k, -1] for k in d]).T
    a.set_title("(c)  Regular graphs", loc="left")
    a.axhline(0, color=BLACK, lw=.6)
    a.axvspan(2.65, 4.35, color=BLUE, alpha=.07, lw=0)
    for y, col, mark, label in zip(values, [BLUE,RED], ["o","s"], [r"$C_6$ (log loss)", r"$M_6$ (energy)"]):
        series(a,d,y/(d*(d-1)),col,mark,label)
    a.set(xticks=d,xlabel="Degree $d$",ylabel=r"Difference / $[nd(d-1)]$")
    a.legend(loc="lower left")
    save(fig, "geometry")


def ensemble(hs, mat):
    fig, ax = axes(2, 2, 4.20)
    for j, key in enumerate(["error","tv"]):
        a = ax[0,j]
        a.set_title(["(a)  State preparation","(b)  Basis measurement"][j],loc="left")
        a.set_yscale("log")
        for method, color, mark, label in (("prob",RED,"^","Probability"),("coh",BLACK,"s","Coherent"),
                                           ("two",BLUE,"o","Two drives")):
            q1, med, q3 = np.quantile(mat(method,key), [.25,.5,.75], axis=0)
            a.fill_between(hs, q1, q3, color=color, alpha=.105, lw=0)
            series(a, hs, med, color, mark, label)
        a.set_ylabel(["Median infidelity","Median total variation"][j])
        time_axis(a,[.01,.02,.04,.08,.15,.30],True)
        a.legend(loc="lower right" if not j else "upper left", fontsize=8.5)
        ratio = mat("coh",key)/mat("two",key)
        counts = np.sum(ratio>1,axis=0)
        print(key, "paired counts",counts, "median ratios", np.median(ratio,axis=0))
        label = ["Infidelity", "Total variation"][j]
        series(ax[1,1],hs,counts,[BLUE,RED][j],["o","D"][j],label,ls=["-","--"][j])
        if not j:
            a = ax[1,0]
            a.set_title("(c)  Paired infidelity ratio",loc="left")
            a.set_yscale("log")
            a.axhline(1,ls="--",color=GREY,lw=1)
            for h, y in zip(hs, ratio.T):
                a.scatter(np.full(len(y),h), y, color=BLUE, alpha=.45,s=8,edgecolors="none")
            a.plot(hs,np.median(ratio,axis=0),color=BLACK,marker="_",ms=8,mew=1.3,lw=1.2,label="Median ratio")
            a.set_ylabel(r"$\mathcal{E}_{\rm coh}/\mathcal{E}_{\rm two}$")
            a.legend(loc="upper right")
            time_axis(a,[.01,.02,.04,.08,.15,.30],True)
    a = ax[1,1]
    a.set_title("(d)  Lower error with two drives",loc="left")
    a.set(ylabel="Count out of 42",ylim=(0,45),yticks=[0,10,20,30,42])
    time_axis(a,[0,.05,.1,.15,.2,.25,.3])
    a.legend(loc="lower left")
    save(fig,"ensemble")


def channel_curves():
    rows = load_rows("channels.csv")
    table = {(r["graph"], float(r["h"]), float(r["depol"]), r["method"]): float(r["error"])
             for r in rows if float(r["phase_flip"]) == 0}
    hs = sorted({h for g,h,p,m in table})
    assert len(table) == 144
    fig, axes_pair = axes(1, 2, 2.33)
    for a, graph, title in zip(axes_pair, ["P6","star"],["(a)  Six-spin path","(b)  Four-spin star"]):
        a.set_title(title,loc="left")
        a.axhline(1,color=GREY,lw=.85,ls="--")
        a.set(ylim=(.1,5.46),ylabel=r"Infidelity ratio $\mathcal{E}_{\rm coh}/\mathcal{E}_{\rm two}$")
        for k, color, mark in zip([5,4,3],[BLUE,BLACK,RED],["o","s","^"]):
            ratios = [table[graph,h,10.**-k,"coh"]/table[graph,h,10.**-k,"two"] for h in hs]
            series(a,hs,ratios,color,mark,r"$p=10^{-"+str(k)+"}$")
            print(graph,k,"first h above unity", next(h for h,v in zip(hs,ratios) if v>1))
        a.legend(loc="upper right")
        time_axis(a,[0,.05,.1,.15,.2])
    save(fig,"channels")


def extended(hs, mat):
    fig, (a,b) = axes(1,2,2.72)
    a.set_title("(a)  Dependence on size",loc="left")
    b.set_title("(b)  Dependence on couplings",loc="left")
    for panel in (a,b):
        panel.axhline(1, ls="--", color=GREY, lw=1)
        panel.set_ylabel(r"$\mathcal{E}_{\rm coh}/\mathcal{E}_{\rm two}$")
    for name, label, color, mark in zip(["P","C","square","triangle"],
                                         ["Path","Ring","Square strip","Triangular strip"],
                                         COLORS,["s","o","D","^"]):
        graphs = [name+str(n) for n in [8,12,16]]
        y = mat("coh",graphs=graphs)/mat("two",graphs=graphs)
        series(a,[8,12,16],y[:,hs==.2].ravel(),color,mark,label)
    a.set(xticks=[8,12,16],xlim=(7.4,16.6),ylim=(.42,2.45),xlabel=r"Spins $n$ at $h=0.20$")
    a.legend(ncol=2,loc="upper right",columnspacing=1)
    # Expand the two tightly clustered classes without changing the common scale.
    detail = b.inset_axes([.135, .50, .485, .445])
    detail.set(xlim=(-.5, 1.5), ylim=(.72, 1.065), yticks=[.8, .9, 1.],
               xticks=[0, 1], xticklabels=["Unit", "Signed"])
    detail.tick_params(labelsize=8, pad=2, axis="x", length=0)
    detail.tick_params(labelsize=8, pad=2, axis="y")
    detail.axhline(1, ls="--", color=GREY, lw=.8)
    labels = []
    for j, (name, label) in enumerate([("regular", "Unit"), ("signed", "Signed"),
                                       ("weighted", "Weighted")]):
        graphs = [name+str(i) for i in range(8)]
        y = (mat("coh",graphs=graphs)/mat("two",graphs=graphs))[:,hs==.2].ravel()
        print(name,"h=.20 ratios",y)
        color = COLORS[j]
        y = np.sort(y)
        b.scatter(j + np.linspace(-.39, .21, len(y)), y, s=20, color=color,
                  edgecolor="white", lw=.4, zorder=3)
        if j < 2:
            detail.scatter(j + np.linspace(-.38, .38, len(y)), y, s=17,
                           color=color, edgecolor="none", zorder=3)
        q1, med, q3 = np.quantile(y, [.25, .5, .75])
        x = j + .365
        b.vlines(x, q1, q3, color=color, lw=1.3)
        b.hlines([q1, q3], x-.055, x+.055, color=color, lw=1)
        b.hlines(med, x-.085, x+.085, color=color, lw=2.2)
        labels.append(f"{label}\n{np.count_nonzero(y > 1)}/{len(y)} above 1")
    b.set(xticks=range(3), xticklabels=labels, xlim=(-.5, 2.5), ylim=(.6, 2.55),
          yticks=[.75, 1, 1.5, 2, 2.5], yticklabels=["0.75", "1.0", "1.5", "2.0", "2.5"])
    b.tick_params(axis="x", length=0, pad=4)
    save(fig,"extended")


def control_curves():
    rows = load_rows("controls.csv")
    hs = sorted({float(r["h"]) for r in rows})
    fig, panels = axes(2,2,4.76)
    for graph, title, panel in zip(["P6","C8","star"],
                                  ["(a)  Six-spin path","(b)  Eight-spin ring","(c)  Four-spin star"],
                                  panels.flat):
        panel.set_title(title, loc="left")
        by_graph = [r for r in rows if r["graph"]==graph]
        for name,label,color,marker in zip(["ideal","drive","scaled","joint"],
                                           ["Ideal","Drive","Scaled","Joint"],COLORS,["o","s","^","D"]):
            data = np.array([[float(r["error"]) for r in by_graph if r["model"]==name and float(r["h"])==h]
                             for h in hs])
            assert data.shape == (9,1 if name=="ideal" else 128)
            lo,md,hi = np.quantile(data,[.25,.50,.75],axis=1)
            panel.fill_between(hs,lo,hi,color=color,lw=0,alpha=.105)
            series(panel,hs,md,color,marker,label)
        panel.set(yscale="log",ylim=(1e-11,.06),ylabel="Median infidelity")
        panel.legend(ncol=2,loc="upper left",columnspacing=.8)
        time_axis(panel,[.01,.02,.04,.08,.15,.20],True)
    a=panels[1,1]
    a.set_title("(d)  Parent Hamiltonian",loc="left")
    a.axhline(0,color=GREY,lw=.7)
    for g,color,label,marker in zip(["P6","C8","star"],[BLACK,BLUE,RED],
                                    [r"$P_6$",r"$C_8$",r"$K_{1,3}$"],["s","o","^"]):
        d = sorted((float(r["h"]),float(r["gap"]),float(r["bound_gap"]))
                   for r in rows if r["graph"]==g and r["model"]=="ideal")
        x,exact,bound = np.array(d).T
        series(a,x,exact,color,marker,label,ls="-")
        if g != "C8":
            desc = r"$\Delta_0$ ($P_6$, $C_8$)" if g == "P6" else r"$\Delta_0$ ($K_{1,3}$)"
            a.plot(x, bound, color=color, lw=1, ls="--" if g == "P6" else ":", label=desc)
    time_axis(a,[0,.05,.10,.15,.20])
    a.set_ylabel("Gap")
    handles, labels = a.get_legend_handles_labels()
    order = [0, 2, 3, 1, 4]
    a.legend([handles[j] for j in order], [labels[j] for j in order],
             loc="lower left", fontsize=8.5, labelspacing=.15, frameon=True,
             facecolor="white", edgecolor="none", framealpha=1)
    a.set_ylim(-.26,1.06)
    save(fig,"controls")


if __name__ == "__main__":
    sampler()
    h, values = temp_data()
    geometry(h,values)
    ensemble(h,values)
    channel_curves()
    extended(h,values)
    control_curves()
