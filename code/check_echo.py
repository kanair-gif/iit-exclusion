"""Independently sum the three-response histories using integer weights.

Every physical state is included at each step, 128 in the seven-unit
network and 256 in the eight-unit network. The projection to the
last three units is formed after the independent unit updates. No code
that evaluates IIT quantities is used in this calculation.
"""
import csv
from fractions import Fraction as F
from itertools import product
from math import lcm, prod


def integer_table(b=None):
    """Exact transition weights. With b supplied, prepend unit 0."""
    n = 7 if b is None else 8
    states = list(product((0, 1), repeat=n))
    q, half = F(19, 20), F(1, 2)
    table = {}
    for x in states:
        def factor(j, gain):
            # Unit 0 is present only when n = 8.
            return 1 if x[j+n-8] else gain

        table[x] = ([q] if n == 8 else []) + [
            q * factor(2, F(92, 100)),
            q * factor(1, half) * factor(3, F(9, 10)) * (factor(0, b) if n == 8 else 1),
            q * factor(2, half) * factor(4, F(91, 100)),
            q * factor(3, half) * factor(7, F(92, 100)),
            q * factor(4, half) * factor(7, F(98, 100)),
            q * factor(5, half),
            q * factor(6, half),
        ]
    den = lcm(*(p.denominator for row in table.values() for p in row))
    matrix = []
    for x in states:
        w = [int(p * den) for p in table[x]]
        weights = [prod(a if v else den-a for a, v in zip(w, y)) for y in states]
        assert sum(weights) == den**n
        matrix.append(weights)
    return matrix, den**n


def all_histories(matrix, x1, test):
    # In the eight-unit comparison the extra input 0 complements 1.
    prefix = "" if len(matrix)==128 else str(1-x1)
    initial = int(prefix+f"{x1}111{test}11", 2)
    mass = {(0, initial): 1}
    for step in range(3):
        following = {}
        for (path, x), weight in mass.items():
            for y, p in enumerate(matrix[x]):
                key = (8*path + y % 8, y)
                following[key] = following.get(key, 0) + weight*p
        mass = following
    totals = [0]*512
    for (path, y), weight in mass.items():
        totals[path] += weight
    return totals
