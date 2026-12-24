"""The circuits, as probability tables. Units keep the labels used in the paper.

q[j] is the probability that unit j turns on when all its inputs are on.
w[(i, j)] multiplies that probability when unit i is off.
"""
from itertools import product
import numpy as np


def chain(q, a, b):
    """Six-unit chain of the paper, units 1..6. b[k] is the factor from k+2 to k+1."""
    w = {(i, i + 1): a for i in range(1, 6)}
    w.update({(i + 2, i + 1): b[i] for i in range(5)})
    return dict(labels=tuple(range(1, 7)), q=[q] * 6, w=w,
                states={"unit1_on": (1,) * 6, "unit1_off": (0,) + (1,) * 5})


def spaced(lo, hi, k):
    return [lo + (hi - lo) * i / (k - 1) for i in range(k)]


d = 1 / 600
CIRCUITS = {
    # New example. Units 0 and 1 have the same factor on unit 2, so the choice is erased in one update.
    "two_input_chain": dict(
        labels=tuple(range(7)),
        q=[.99, .99, .99, .90, .92, .90, .90],
        w={(0, 2): .30, (1, 2): .30, (2, 3): .30, (3, 4): .80, (4, 5): .65, (5, 6): .75,
           (2, 1): .60, (3, 2): .35, (4, 3): .55, (5, 4): .85, (6, 5): .90},
        states={"A": (0, 1, 1, 1, 1, 1, 1), "B": (1, 0, 1, 1, 1, 1, 1), "both_on": (1,) * 7}),
    # Eight-unit loop (Appendix C).
    "eight_unit": dict(
        labels=tuple(range(8)), q=[.95] * 8,
        w={(2, 1): .92, (0, 2): .5, (1, 2): .5, (3, 2): .90, (2, 3): .5, (4, 3): .91, (3, 4): .5,
           (7, 4): .92, (4, 5): .5, (7, 5): .98, (5, 6): .5, (6, 7): .5},
        states={"A": (0,) + (1,) * 7, "B": (1, 0) + (1,) * 6}),
    # Six-unit chain of the manuscript, both networks.
    "six_unit_standard": chain(.95, .5, [.92] + spaced(.90, .91, 4)),
    "six_unit_low_noise": chain(1 - d, d, [1 - 1.5 * d] + spaced(1 - 2 * d, 1 - d, 4)),
}


def p_on(c, x):
    """Probability of each unit being on next, given state x (one value per label)."""
    pos = {u: k for k, u in enumerate(c["labels"])}
    p = list(c["q"])
    for (i, j), f in c["w"].items():
        if not x[pos[i]]:
            p[pos[j]] = p[pos[j]] * f
    return p


def table(c, little_endian):
    """2^n rows of P(on). PyPhi wants the first unit to vary fastest."""
    n = len(c["labels"])
    xs = ([(k >> i) & 1 for i in range(n)] for k in range(2 ** n)) if little_endian else product((0, 1), repeat=n)
    return np.array([[float(v) for v in p_on(c, x)] for x in xs])
