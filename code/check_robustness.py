"""How far can the parameters of the two-input chain move before the result changes?

Part 1. Every factor and every 1-q is multiplied by an independent random number in [1-s, 1+s].
        Inputs 0 and 1 keep a common factor, so the choice is still erased. A draw passes if every
        comparison between neighbouring candidates that fixes the outcome keeps its direction, at the
        micro grain and with pair units, with and without the 2026 bound. Larger systems are not rescored.
Part 2. Smaller sample at s = 5%: the actual selection, over systems of at most three units that
        cover at most four micro units, 2026 formula.
Part 3. Input 0 factor .29 or .31 instead of .30: selection within the limits of part 2.
Seeds are fixed. Usage: python check_robustness.py [1] [2] [3]
"""
import random
import sys
from grain import *

BASE = CIRCUITS["two_input_chain"]
PAIRS = ((1, 2), (2, 3), (3, 4), (4, 5), (5, 6))
MAPS = [tuple((k >> i) & 1 for i in range(4)) for k in range(1, 8)]   # complements give the same score
WANT = {"A": ["23", "45"], "B": ["12", "34", "56"]}


def draw(seed, s):
    r = random.Random(f"{seed}:{s}"); j = lambda v: min(.999, v * (1 + r.uniform(-s, s)))
    w = {k: j(v) for k, v in BASE["w"].items()}; w[(0, 2)] = w[(1, 2)]
    return dict(BASE, q=[1 - j(1 - v) for v in BASE["q"]], w=w)


def orderings(job):
    seed, s = job; c = draw(seed, s) if s else BASE; sub = build(c); worst = {}
    for f in ("2026", "2023"):
        with pyphi.config.override(**FORMULA[f]):
            phi = lambda st, sy: float(make(sub, st, sy).sia().phi)
            mic, sel, tri = {}, {}, {}
            for t in "AB":
                st = c["states"][t]
                for p in PAIRS:
                    mic[t, p] = phi(st, tuple(m.micro_unit(i) for i in p))
                    sel[t, p] = max([mic[t, p]] + [phi(st, (m.MacroUnit(p, 1, g),)) for g in MAPS])
            tri["3|12"] = max(phi(c["states"]["A"], (m.micro_unit(3), m.MacroUnit((1, 2), 1, g))) for g in MAPS)
            tri["1|23"] = max(phi(c["states"]["B"], (m.micro_unit(1), m.MacroUnit((2, 3), 1, g))) for g in MAPS)
            for g, v in (("micro", mic), ("selected", sel)):
                pairs = {"A 23>12": (v["A", (2, 3)], v["A", (1, 2)]), "A 23>34": (v["A", (2, 3)], v["A", (3, 4)]),
                         "A 45>56": (v["A", (4, 5)], v["A", (5, 6)]), "B 12>23": (v["B", (1, 2)], v["B", (2, 3)]),
                         "B 34>45": (v["B", (3, 4)], v["B", (4, 5)])}
                if g == "selected":
                    pairs["A 23>3|12"] = (sel["A", (2, 3)], tri["3|12"]); pairs["B 12>1|23"] = (sel["B", (1, 2)], tri["1|23"])
                for k, (a, b) in pairs.items():
                    worst[f"{g} {f} {k}"] = a / b if b > 1e-9 else 99.
    return worst


def selection(c):
    sub = build(c); res = {}
    for t in "AB":
        st = c["states"][t]
        with pyphi.config.override(**FORMULA["2026"]):
            S = [s for s in systems(units(c, sub, st, 3, "EXHAUSTIVE")) if len(s) == 1 or (len(s) <= 3 and len(micro_set(s)) <= 4)]
            sc = [(s, float(make(sub, st, s).sia().phi)) for s in S]
            for g in ("micro", "selected"):
                won = select([x for x in sc if g == "selected" or all(len(ids(u)) == 1 for u in x[0])],
                             lambda s: float(make(sub, st, s).ces().big_phi))
                res[t, g] = sorted("".join(map(str, sorted(micro_set(w[0])))) for w in won)
    return res


def pick(job):
    kind, v = job
    if kind == "draw":
        return selection(draw(v, .05))
    return selection(dict(BASE, w={**BASE["w"], (0, 2): v}))


if __name__ == "__main__":
    parts = sys.argv[1:] or ["1", "2", "3"]
    with ProcessPoolExecutor(WORKERS) as ex:
        if "1" in parts:
            base = orderings((0, 0)); k = min(base, key=base.get)
            print(f"1. Smallest ratio at the published values: {base[k]:.3f} ({k})")
            for s in (.02, .05, .10):
                R = list(ex.map(orderings, [(i, s) for i in range(120)]))
                for g in ("micro", "selected"):
                    ok = sum(all(v > 1 for k, v in r.items() if k.startswith(g)) for r in R)
                    print(f"   +-{s:.0%}, {g} grain: {ok} of {len(R)} draws keep every ordering")
                print(f"   +-{s:.0%}, both grains: {sum(all(v > 1 for v in r.values()) for r in R)} of {len(R)}", flush=True)
        if "2" in parts:
            R = list(ex.map(pick, [("draw", i) for i in range(48)]))
            for g in ("micro", "selected"):
                print(f"2. +-5%, {g} grain: {sum(all(r[t, g] == WANT[t] for t in 'AB') for r in R)} of {len(R)} draws select the published complexes", flush=True)
        if "3" in parts:
            for f, r in zip((.29, .31), ex.map(pick, [("input", .29), ("input", .31)])):
                print(f"3. Input 0 factor {f}: A micro {r['A', 'micro']} selected {r['A', 'selected']}, B micro {r['B', 'micro']} selected {r['B', 'selected']}")
