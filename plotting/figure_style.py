"""Common line and type specifications at the final two-column print width."""
import matplotlib as mpl

BLACK, BLUE, RED, GREEN = "#171717", "#2459AD", "#BE352B", "#00734B"
GREY = "#696969"
COLORS = (BLACK, BLUE, RED, GREEN)


def configure():
    mpl.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix",
        "font.size": 9, "axes.titlesize": 9, "axes.titleweight": "normal",
        "axes.titlepad": 5, "axes.labelpad": 2.5, "axes.linewidth": .6,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
        "ytick.right": True, "xtick.major.width": .6, "ytick.major.width": .6,
        "xtick.minor.width": .45, "ytick.minor.width": .45,
        "xtick.major.size": 3, "ytick.major.size": 3, "legend.frameon": False,
        "legend.handletextpad": .5, "legend.borderpad": .25,
        "legend.labelspacing": .25, "legend.handlelength": 1.45,
        "axes.edgecolor": BLACK, "text.color": BLACK, "pdf.fonttype": 42,
    })
