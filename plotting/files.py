"""Load the selected simulation data and export each figure in two formats."""
from csv import DictReader
import matplotlib.pyplot as plt
from experiments.paths import DATA, FIGURES


def rows(filename):
    with (DATA / filename).open(newline="") as stream:
        return list(DictReader(stream))


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / (name + ".pdf"), metadata={"CreationDate": None})
    fig.savefig(FIGURES / (name + ".png"), dpi=300)
    plt.close(fig)
