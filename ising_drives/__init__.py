"""Two global Ising drives for high-temperature coherent Gibbs states."""
from .circuit import angles, energies, eval_state, metrics, rules, target


def prepare(n, edges, h):
    """Return the universal two-drive state for an iterable of (i, j, coupling)."""
    return eval_state(angles(h), energies(n, edges), n)
