"""Two-input chain. Run from code with python -B check_chain_ping.py.

Only the first update uses the specified outgoing signals. The second
update is unforced. All probabilities are exact until decimal output.
"""
import csv
from fractions import Fraction as F
from itertools import product
from math import prod
from pathlib import Path

Q = tuple(F(v, 100) for v in (99, 99, 99, 90, 92, 90, 90))
W = {edge: F(v, 100) for edge, v in {
    (0, 2): 30, (1, 2): 30, (2, 3): 30, (3, 4): 80, (4, 5): 65, (5, 6): 75,
    (2, 1): 60, (3, 2): 35, (4, 3): 55, (5, 4): 85, (6, 5): 90,
}.items()}
A, B = (0, 1, 1, 1, 1, 1, 1), (1, 0, 1, 1, 1, 1, 1)
STATES = list(product((0, 1), repeat=7))
EDGES = sorted(edge for edge in W if edge[0] in (3, 4, 5, 6))


def p_on(x, signals):
    p = list(Q)
    for (i, j), factor in W.items():
        if not signals.get((i, j), x[i]):
            p[j] *= factor
    return p


def row(x, signals):
    """Joint distribution from conditionally independent unit updates."""
    p = p_on(x, signals)
    return [prod(q if bit else 1 - q for bit, q in zip(y, p)) for y in STATES]


def main():
    rows = []
    for pulse in (0, 1):
        for trial, x in (("A", A), ("B", B)):
            # Change only 5->6. Unit 5 still sends one to unit 4.
            law = row(x, {(5, 6): pulse})
            p4 = sum(q for y, q in zip(STATES, law) if y[4])
            p6 = sum(q for y, q in zip(STATES, law) if y[6])
            p5 = sum(q * p_on(y, {})[5] for y, q in zip(STATES, law))
            assert p4 == F(92, 100)
            assert p6 == (F(675, 1000), F(9, 10))[pulse]
            assert p5 == Q[5] * (p4 + (1 - p4)*W[4, 5]) * (p6 + (1 - p6)*W[6, 5])
            rows.append([trial, pulse, *(f"{float(p):.6f}" for p in (p4, p6, p5))])
            print(f"{trial}, 5->6 = {pulse}. P(6 on at 1) = {p6}, P(5 on at 2) = {p5} ({float(p5):.6f})")

    assert len(EDGES) == 7
    print("Outgoing edges:", ", ".join(f"{i}->{j}" for i, j in EDGES))
    count = consistent = 0
    for values in product((0, 1), repeat=len(EDGES)):
        command = dict(zip(EDGES, values))
        a, b = row(A, command), row(B, command)
        assert a == b and sum(a) == 1
        count += 1
        if all(command[i, i-1] == command[i, i+1] for i in (3, 4, 5)):
            consistent += 1
    assert (count, consistent) == (128, 16)
    print(f"PASS. All {len(STATES)} next-state probabilities agree for each of {count} commands.")
    print(f"{consistent} commands set all outgoing signals from each unit alike.")
    path = Path(__file__).resolve().parents[1] / "results" / "chain_ping.csv"
    with path.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["trial", "signal 5->6", "P(4 on at 1)", "P(6 on at 1)", "P(5 on at 2)"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
