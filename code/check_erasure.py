"""Can anything after time zero tell A from B? Exact fractions and NumPy only, no PyPhi.

1. Next-state distributions of A and B for every shared setting of units 2-6.
2. How often A and B arise spontaneously, and the chance of returning to all on.
3. When units 5 and 6 first differ from the control with both inputs on.
4. A pulse at unit 6 or unit 5 and the reply, in A and in B.
5. The bound on discriminability if the two input factors are not equal.
"""
import csv
from fractions import Fraction as F
from itertools import product
from circuits import CIRCUITS, p_on

c = CIRCUITS["two_input_chain"]
E = dict(c, q=[F(round(v * 100), 100) for v in c["q"]], w={k: F(round(v * 100), 100) for k, v in c["w"].items()})
X = list(product((0, 1), repeat=7)); A, B, ON = (c["states"][s] for s in ("A", "B", "both_on"))


def row(x, circuit=E):
    p = p_on(circuit, x); out = []
    for y in X:
        w = F(1)
        for s, t in zip(p, y):
            w *= s if t else 1 - s
        out.append(w)
    return out


R = {x: row(x) for x in X}
assert all(R[(0, 1) + z] == R[(1, 0) + z] for z in product((0, 1), repeat=5))
print("1. A and B: all 128 next-state probabilities agree exactly for each of the 32 shared settings.")
ix = X.index
assert R[ON][ix(A)] == R[ON][ix(B)] and R[A][ix(ON)] == R[B][ix(ON)]
print(f"2. From all on: A {float(R[ON][ix(A)]):.10f}, B {float(R[ON][ix(B)]):.10f}. Back to all on next: {float(R[A][ix(ON)]):.10f} from either.")

import numpy as np
M = np.array([[float(v) for v in R[x]] for x in X]); Y = np.array(X)
rows = []
for nm, s in (("both_on", ON), ("A", A), ("B", B)):
    v = np.eye(128)[ix(s)]
    for t in range(1, 9):
        v = v @ M; rows.append((nm, t, *[f"{p:.9f}" for p in v @ Y[:, 2:]]))
with open("../results/arrival.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["start", "update"] + [f"P({u} on)" for u in range(2, 7)]); w.writerows(rows)
tab = {(r[0], r[1]): r[2:] for r in rows}
assert all(tab["A", t] == tab["B", t] for t in range(1, 9))
for u in (5, 6):
    first = next(t for t in range(1, 9) if tab["A", t][u - 2] != tab["both_on", t][u - 2])
    print(f"3. Unit {u}: first differs from the control at update {first} ({tab['A', first][u-2]} in A and B, {tab['both_on', first][u-2]} with both on).")

rows = []
for site, reply in ((6, 5), (5, 6)):
    for pulse in (0, 1):
        for nm, s in (("A", A), ("B", B)):
            x = list(s); x[site] = pulse
            rows.append((site, pulse, nm, reply, float(p_on(E, x)[reply])))
with open("../results/pulse.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["pulse at", "set to", "trial", "reply at", "P(reply on) at update 1"]); w.writerows(rows)
print("4. Pulse:", "; ".join(f"{a} set to {p} in {t}: P({b} on) = {v:.4f}" for a, p, t, b, v in rows))

for f0 in (F(29, 100), F(31, 100)):
    G = dict(E, w={**E["w"], (0, 2): f0})
    tv = max(sum(abs(a - b) for a, b in zip(row((0, 1) + z, G), row((1, 0) + z, G))) / 2 for z in product((0, 1), repeat=5))
    print(f"5. Input 0 factor {float(f0):.2f}: total variation at most {float(tv):.6f}, so best single-trial accuracy {float((1 + tv) / 2):.6f}.")
