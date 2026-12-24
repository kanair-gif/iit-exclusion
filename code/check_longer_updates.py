"""Partial check of coarser temporal grain for the new example.

Units may span one, two or three updates, with at most two micro units each. The past is taken to be
all on. Each scan covers the systems whose longest unit spans exactly that many updates, since shorter
ones belong to run_new_circuit.py or the previous scan. Two updates: systems of at most three units.
Three updates: at most two. Winners are taken in order of phi_s. A rival counts only if it overlaps
the winner and shares nothing with the complexes already selected (recursive exclusion).
Mappings are PyPhi's standard families. This is a bounded search and settles nothing beyond it.
"""
import itertools
from collections import Counter
from grain import *

C = CIRCUITS["two_input_chain"]


def scan(job):
    trial, span, most, k, n = job
    sub = build(C); st = C["states"][trial]; past = ((1,) * 7,) * (span - 1) + (st,)
    pool = [u for u in m.intrinsic_units(sub, past, bounds=m.SearchBounds(max_constituents=2, max_update_grain=span), progress=False).units if 0 not in ids(u)]
    S = [s for r in range(1, most + 1) for s in itertools.combinations(pool, r)
         if len(micro_set(s)) == sum(len(ids(u)) for u in s) and max(u.update_grain for u in s) == span]
    best, bad, done = {}, Counter(), 0
    for s in S[k::n]:
        try:
            v = float(m.MacroSystem.from_micro(sub, s, past).sia().phi); done += 1
        except Exception as e:
            bad[f"{type(e).__name__}: {str(e)[:110]}"] += 1; continue
        lab = "|".join("".join(map(str, ids(u))) + f"@{u.update_grain}" for u in s)
        best[lab] = max(best.get(lab, 0), v)
    return best, bad, done


if __name__ == "__main__":
    won = {"A": {"23": .277903, "45": .147233}, "B": {"12": .372149, "34": .203510, "56": .097003}}
    with ProcessPoolExecutor(WORKERS) as ex:
        for span, most in ((2, 3), (3, 2)):
            for t in "AB":
                P = list(ex.map(scan, [(t, span, most, k, WORKERS) for k in range(WORKERS)]))
                best = {}; bad = Counter()
                for b, e, _ in P:
                    bad += e
                    for lab, v in b.items():
                        best[lab] = max(best.get(lab, 0), v)
                print(f"Trial {t}, longest unit {span} updates, up to {most} units: {sum(p[2] for p in P)} systems scored, {sum(bad.values())} not scored {dict(bad) if bad else ''}")
                gone = set(); cover = lambda l: set("".join(x.split("@")[0] for x in l.split("|")))
                for w, phi in sorted(won[t].items(), key=lambda x: -x[1]):
                    lab, v = max(((l, v) for l, v in best.items() if cover(l) & set(w) and not cover(l) & gone), key=lambda x: x[1])
                    gone |= set(w)
                    print(f"   {w} at one update {phi:.6f}. Best remaining rival with a longer update {lab} {v:.6f}", flush=True)
                    assert phi > v
