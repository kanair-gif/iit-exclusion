"""Selection of complexes over systems of micro and macro units, using PyPhi 2.0.0rc4.

A macro unit groups micro units over one update and maps their joint states onto on/off.
PyPhi's intrinsic_units() keeps a group only if it is maximally irreducible within.
Two systems overlap if they share a micro unit. phi_s ties are broken by the larger Phi.
"""
import os
os.environ.setdefault("PYPHI_WELCOME_OFF", "1"); os.environ.setdefault("PYPHI_AGENT_NOTE_OFF", "1")
from concurrent.futures import ProcessPoolExecutor
import pyphi
import pyphi.macro as m
from circuits import CIRCUITS, table

pyphi.config.progress_bars = False
WORKERS = max(1, min(8, (os.cpu_count() or 2) - 1))
FORMULA = {"2023": pyphi.iit4_2023, "2026": pyphi.iit4_2026}   # without / with the bound of Mayner et al.
TIE = 1e-9
ids = lambda u: tuple(u.constituents)
micro_set = lambda s: frozenset().union(*map(ids, s))


def build(c):
    return pyphi.Substrate(table(c, little_endian=True))


def name(c, s):
    lab = lambda u: "".join(str(c["labels"][i]) for i in ids(u))
    return "|".join(lab(u) + ("[" + "".join(map(str, u.mapping)) + "]" if len(ids(u)) > 1 else "") for u in s)


def units(c, sub, state, size, mappings):
    """Admissible units, leaving out micro units without inputs (they cannot belong to an integrated system)."""
    fed = {c["labels"].index(j) for _, j in c["w"]}
    b = m.SearchBounds(max_constituents=size, mappings=mappings)
    return [u for u in m.intrinsic_units(sub, (state,), bounds=b, progress=False).units if set(ids(u)) <= fed]


def systems(pool):
    def grow(i, used):
        yield ()
        for j in range(i, len(pool)):
            k = set(ids(pool[j]))
            if not k & used:
                for r in grow(j + 1, used | k):
                    yield (pool[j],) + r
    return sorted((s for s in grow(0, set()) if s), key=lambda s: (-len(s), [ids(u) for u in s]))


def make(sub, state, s):
    if any(len(ids(u)) > 1 for u in s):
        return m.MacroSystem.from_micro(sub, s, (state,))
    return pyphi.System(sub, state, subset=tuple(ids(u)[0] for u in s))


def _shard(job):
    circuit, state_name, formula, size, mappings, k, n = job
    c = CIRCUITS[circuit]; sub = build(c); state = c["states"][state_name]
    with pyphi.config.override(**FORMULA[formula]):
        pool = units(c, sub, state, size, mappings)
        return [(i, float(make(sub, state, s).sia().phi)) for i, s in list(enumerate(systems(pool)))[k::n]]


def select(scored, phi_of):
    """Recursive exclusion. Returns (system, phi_s, best overlapping rival, tie note)."""
    left = [(s, p) for s, p in scored if p > 1e-10]; won = []
    while left:
        top = max(p for _, p in left)
        tied = [s for s, p in left if top - p < TIE]
        big = {id(s): phi_of(s) for s in tied} if len(tied) > 1 else {}
        w = max(tied, key=lambda s: big.get(id(s), 0))
        hit = [(s, p) for s, p in left if s is not w and micro_set(s) & micro_set(w)]
        rival = max(((p, s) for s, p in hit), key=lambda t: t[0], default=(0., None))
        note = f"tie, Phi {big[id(w)]:.6f} against {big[id(rival[1])]:.6f}" if rival[1] is not None and top - rival[0] < TIE else ""
        won.append((w, top, rival, note))
        left = [(s, p) for s, p in left if not micro_set(s) & micro_set(w)]
    return won


def run(jobs, size, mappings):
    """jobs: list of (circuit, state name, formula). Yields rows for printing and CSV."""
    todo = [j + (size, mappings, k, WORKERS) for j in jobs for k in range(WORKERS)]
    with ProcessPoolExecutor(WORKERS) as ex:
        out = list(ex.map(_shard, todo))
    for a, (circuit, state_name, formula) in enumerate(jobs):
        c = CIRCUITS[circuit]; sub = build(c); state = c["states"][state_name]
        phi = dict(x for part in out[a * WORKERS:(a + 1) * WORKERS] for x in part)
        with pyphi.config.override(**FORMULA[formula]):
            pool = units(c, sub, state, size, mappings); S = systems(pool)
            scored = [(s, phi[i]) for i, s in enumerate(S)]
            best = {}
            for sy, p in scored:
                best[micro_set(sy)] = max(best.get(micro_set(sy), 0), p)
            larger = sorted("".join(str(c["labels"][i]) for i in sorted(k)) for k, p in best.items()
                            if len(k) > 2 and p > 1e-10 and p > max((v for q, v in best.items() if q < k), default=0))
            macros = sorted({"".join(str(c["labels"][i]) for i in ids(u)) for u in pool if len(ids(u)) > 1})
            for grain in ("micro", "selected"):
                sub_scored = [(s, p) for s, p in scored if grain == "selected" or all(len(ids(u)) == 1 for u in s)]
                for w, p, (rp, r), note in select(sub_scored, lambda s: float(make(sub, state, s).ces().big_phi)):
                    ces = make(sub, state, w).ces()
                    yield dict(circuit=circuit, state=state_name, formula=formula, grain=grain, complex=name(c, w),
                               phi_s=f"{p:.6f}", best_overlapping_rival=name(c, r) if r else "", rival_phi_s=f"{rp:.6f}",
                               note=note, Phi=f"{float(ces.big_phi):.6f}", distinctions=len(list(ces.distinctions)),
                               systems_scored=len(sub_scored), admissible_macro_units=" ".join(macros),
                               sets_of_3_or_more_that_beat_all_their_parts=" ".join(larger) or "none")


def report(rows, path):
    import csv
    rows = list(rows)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    last = None
    for r in rows:
        head = (r["circuit"], r["state"], r["formula"], r["grain"])
        if head != last:
            print(f"\n{head[0]}, {head[1]}, IIT 4.0 {head[2]} formula, {head[3]} grain "
                  f"({r['systems_scored']} systems, macro units {r['admissible_macro_units']}, "
                  f"sets of 3+ units that beat all their parts: {r['sets_of_3_or_more_that_beat_all_their_parts']})"); last = head
        print(f"  {r['complex']:12s} phi_s {r['phi_s']}  Phi {r['Phi']}  rival {r['best_overlapping_rival']} {r['rival_phi_s']} {r['note']}")
    return rows
