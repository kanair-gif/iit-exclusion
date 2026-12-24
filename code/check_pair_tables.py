"""Run from code with python -B check_pair_tables.py.

Exact rational one-update cause and effect tables for three pairs of
the two-input chain. Floating point is used only for logarithms and display.
"""
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from math import log2, prod
from circuits import CIRCUITS, p_on

base = CIRCUITS["two_input_chain"]
circuit = dict(base, q=[F(str(v)) for v in base["q"]],
               w={e: F(str(v)) for e, v in base["w"].items()})
assert circuit["labels"] == tuple(range(7))
P = {x: p_on(circuit, x) for x in product((0, 1), repeat=7)}
BITS = [(0, 0), (1, 0), (0, 1), (1, 1)]


def prob(p, y):
    return prod(q if bit else 1-q for q, bit in zip(p, y))


def tables(pair, trial):
    """Marginalise the exterior per target for causes, fix it for effects."""
    u = circuit["states"][trial]
    assert all(u[i] == 1 for i in pair)
    outside = [i for i in range(7) if i not in pair]
    weight = defaultdict(F)
    for z, p in P.items():
        weight[tuple(z[i] for i in outside)] += prob(p, u)
    total = sum(weight.values())
    omega = {w: v / total for w, v in weight.items()}
    assert len(omega) == 32 and sum(omega.values()) == 1
    tc, te = [], []
    for x in BITS:
        z = list(u)
        for i, bit in zip(pair, x):
            z[i] = bit
        te.append(tuple(P[tuple(z)][i] for i in pair))
        a = [F(0), F(0)]
        for w, v in omega.items():
            for i, bit in zip(outside, w):
                z[i] = bit
            for j, i in enumerate(pair):
                a[j] += v * P[tuple(z)][i]
        tc.append(tuple(a))
    return tc, te


def macro(t):
    """AND target. Uniformly average its three OFF preimages."""
    z = [prod(row) for row in t]
    return sum(z[:3])/3, z[3]


def micro_score(tc, te):
    # The present 11 state specifies 11 in both directions for these pairs.
    l = [prod(row) for row in tc]
    post = [v/sum(l) for v in l]
    ic = [a*log2(4*a) for a in post]
    ie = []
    for y in BITS:
        a = prob(te[3], y)
        ie.append(a*log2(4*a/sum(prob(row, y) for row in te)))
    assert ic[3] == max(ic) and ie[3] == max(ie)
    # Single directed cuts and the bidirectional cut. No self-input.
    def ratio(t, cut):
        return prod(t[3][i] / (sum(r[i] for r in t)/4) for i in cut)
    a, b = post[3], prod(te[3])
    losses = []
    for cut in [(0,), (1,), (0, 1)]:
        loss = min(a*log2(ratio(tc, cut)), b*log2(ratio(te, cut)))
        losses.append((loss/len(cut), -loss))
    return min(-min(losses)[1], ic[3], ie[3], -log2(a), -log2(b))


def main():
    print("Micro rows: 00 10 01 11. Columns: P(on) in ascending unit order.")
    print("Macro rows: OFF ON. Each entry gives P(AND on).")
    for pair in [(3, 4), (4, 5), (5, 6)]:
        name = ''.join(map(str, pair))
        a, b = (tables(pair, s) for s in ("A", "B"))
        print(f"\nPair {name}")
        for side, x, y in zip(("cause", "effect"), a, b):
            same = name != "34" or side == "effect"
            assert (x == y) == (macro(x) == macro(y)) == same
            for tag, table in ([("A=B", x)] if same else [("A", x), ("B", y)]):
                rows = " ".join(f"({p},{q})" for p, q in table)
                print(f"  {side} {tag} micro {rows}")
                print(f"  {side} {tag} macro", *macro(table))
        assert micro_score(*a) == micro_score(*b)
        print(f"  A=B micro phi_s {micro_score(*a):.9f}")
        if name == "56":
            r, s = macro(a[0])
            q, p = macro(a[1])
            c = s/(s+r)
            assert (p, q, c) == (F(81,100), F(62775,100000), F(40,71))
            assert s/p == r/q and c == p/(p+q)
            accuracy = (p+1-q)/2
            assert accuracy == F(4729,8000)
            print(f"  Pair-state discrimination, equal priors: {float(accuracy):.6f}")
            ic, ie = c*log2(2*c), p*log2(2*p/(p+q))
            score = min(ic, ie, -log2(c), -log2(p))
            assert score == ic and f"{score:.6f}" == "0.097003"
            print(f"  A=B p={p} q={q} c={c} common exterior factor={s/p}")
            print(f"  A=B macro phi_s {score:.9f} ibit, with or without the bound")
    for trial, expected in (("A",F(19305,100000)),("B",F(6435,10000))):
        x = list(circuit["states"][trial])
        vals = []
        for bit in (0,1):
            x[1] = bit
            vals.append(P[tuple(x)][2])
        assert sum(vals)/2 == expected
        print(f"  Randomise 1->2 at the source, trial {trial}: P(2 on)={float(expected):.5f}")
    print("\nPASS. Pair 34 distinguishes equal scores from equal tables.")


if __name__ == "__main__":
    main()
