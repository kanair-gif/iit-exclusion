"""The scores of the two-input chain without PyPhi.

Selected single macro units: written out here from the definitions, for one update.
Micro systems: scored with the manuscript's own system.py, if its folder is given:
    python check_without_pyphi.py --anc .
"""
import sys
from itertools import product
from math import log2
import numpy as np
from circuits import CIRCUITS, table

c = CIRCUITS["two_input_chain"]; n = 7; H = table(c, little_endian=False); X = np.array(list(product((0, 1), repeat=n)))


def joint(P, y):
    return np.where(y, P, 1 - P).prod(-1)


def macro_unit(state, group, mapping):
    """phi_s of one macro unit over one update. mapping[k]: macro state of micro state k, first unit fastest."""
    group = list(group); ext = [i for i in range(n) if i not in group]; k = len(group)
    code = lambda Z: Z @ (1 << np.arange(k))
    g = np.array(mapping); u = np.array(state); now = g[code(u[group])]
    like = joint(H, u)                                    # P(current state | each past state)
    G = np.array([[(i >> j) & 1 for j in range(k)] for i in range(2 ** k)])
    tc = np.zeros((2 ** k, k)); te = np.zeros((2 ** k, k))
    ext_code = X[:, ext] @ (1 << np.arange(len(ext)))
    omega = np.bincount(ext_code, like); omega /= omega.sum()
    for i in range(2 ** k):
        rows = np.where((X[:, group] == G[i]).all(1))[0]
        tc[i] = omega[ext_code[rows]] @ H[rows][:, group]  # average exterior causes, target by target
        te[i] = H[rows[(X[rows][:, ext] == u[ext]).all(1)][0]][group]   # hold present exterior fixed
    def macro(T):                                         # P(macro next = t | macro now = s)
        Q = np.array([[joint(T[i], y) for y in G] for i in range(2 ** k)])
        return np.array([[Q[g == s][:, g == t].sum(1).mean() for t in (0, 1)] for s in (0, 1)])
    Tc, Te = macro(tc), macro(te)
    post = Tc[:, now] / Tc[:, now].sum(); fut = Te[now]; base = Te.mean(0)
    ic = post * np.log2(2 * post); ie = fut * np.log2(fut / base)
    zc, ze = ic.argmax(), ie.argmax()
    loss = min(post[zc] * max(0, log2(Tc[zc, now] / Tc[:, now].mean())), fut[ze] * max(0, log2(fut[ze] / base[ze])))
    return loss, min(loss, ic[zc], ie[ze], -log2(post[zc]), -log2(fut[ze]))


CASES = [("A", (2, 3), (0, 1, 1, 1), .277903), ("A", (1, 2), (0, 1, 0, 0), .207584), ("A", (4, 5), (0, 0, 0, 1), .147233),
         ("A", (5, 6), (0, 0, 0, 1), .097003), ("B", (1, 2), (0, 0, 0, 1), .372149), ("B", (3, 4), (0, 0, 0, 1), .203510),
         ("B", (4, 5), (0, 0, 0, 1), .147233), ("B", (5, 6), (0, 0, 0, 1), .097003)]
print("Macro units: phi_s without and with the 2026 bound, and the PyPhi value")
for s, gr, mp, ref in CASES:
    a, b = macro_unit(c["states"][s], gr, mp)
    print(f"  {s} {''.join(map(str, gr))}[{''.join(map(str, mp))}]  {a:.6f}  {b:.6f}  {ref:.6f}")
    assert abs(a - ref) < 2e-6 and abs(b - ref) < 2e-6

if "--anc" in sys.argv:
    from itertools import combinations
    sys.path.insert(0, sys.argv[sys.argv.index("--anc") + 1])
    from system import candidate, select
    print("Micro systems, scored with the manuscript's system.py (all sets of units 1-6)")
    for s in ("A", "B", "both_on"):
        u = int("".join(map(str, c["states"][s])), 2); like = joint(H, X[u]); w = like / like.sum()
        sc = {I: candidate(n, H, u, w, I)[:2] for r in range(1, 7) for I in combinations(range(1, 7), r)}
        for j, nm in ((0, "with bound"), (1, "without")):
            v = {I: t[j] for I, t in sc.items()}; best = select(v)
            print(f"  {s:8s} {nm:10s}", [("".join(map(str, I)), round(v[I], 6)) for I in best],
                  "best other", max((round(x, 6), "".join(map(str, I))) for I, x in v.items() if I not in best))
    T = {}
    for s in ("A", "B"):
        u = int("".join(map(str, c["states"][s])), 2); like = joint(H, X[u]); w = like / like.sum()
        T[s] = {I: candidate(n, H, u, w, I)[2:] for I in ((3, 4), (4, 5), (5, 6))}
    for I in T["A"]:
        gap = max(float(np.abs(x - y).max()) for x, y in zip(T["A"][I], T["B"][I]))
        print(f"  Largest difference between A and B in the cause and effect tables of {''.join(map(str, I))}: {gap:.1e}")
else:
    print("Micro systems skipped: pass --anc with the manuscript's anc folder.")
