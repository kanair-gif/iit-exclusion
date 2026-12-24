"""Scores of the five neighbouring pairs of the two-input chain (Table 2).

'micro' scores the pair as two units. 'one unit' is the best score of the pair as a single macro
unit over every mapping onto two states (the mapping lists micro states 00, 10, 01, 11).
"""
import csv
from grain import *

if __name__ == "__main__":
    c = CIRCUITS["two_input_chain"]; sub = build(c); rows = []
    maps = [tuple((k >> i) & 1 for i in range(4)) for k in range(1, 8)]
    maps = [tuple(1 - v for v in g) if g[0] else g for g in maps]
    for f in ("2026", "2023"):
        with pyphi.config.override(**FORMULA[f]):
            for t in ("A", "B", "both_on"):
                for p in ((1, 2), (2, 3), (3, 4), (4, 5), (5, 6)):
                    st = c["states"][t]; phi = lambda s: float(make(sub, st, s).sia().phi)
                    u, g = max((phi((m.MacroUnit(p, 1, g),)), g) for g in maps)
                    rows.append((f, t, "".join(map(str, p)), f"{phi(tuple(m.micro_unit(i) for i in p)):.6f}", f"{u:.6f}", "".join(map(str, g))))
    with open("../results/pair_scores.csv", "w", newline="") as h:
        w = csv.writer(h); w.writerow(["formula", "trial", "pair", "micro phi_s", "one-unit phi_s", "mapping"]); w.writerows(rows)
    for r in rows: print(*r)
