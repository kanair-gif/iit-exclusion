"""One-step NumPy cross-check of mixed systems. No PyPhi required.

This script conditions on the supplied search's list of constituent groups.
Each binary pair has seven nonconstant maps up to exchanging 0 and 1.
The six- and eight-unit examples are also tested with all seven (and all
127 maps for the loop). These are finite searches, not a test of every
admissible grouping or temporal scale. For multi-unit systems we use the
paper's directed cuts. For a single unit use intrinsic information without a partition.
"""
import argparse
import csv
from functools import lru_cache
from math import log2
from pathlib import Path
import sys
import numpy as np

from circuits import CIRCUITS, table


@lru_cache(None)
def maps(size):
    """Keep one binary mapping from each complementary pair."""
    n = 2**size
    return tuple(tuple((i >> j) & 1 for j in range(n))
                 for i in range(1, 2**(n-1)))


def systems(available, pool):
    if not available:
        yield ()
        return
    i = min(available)
    rest = available - {i}
    for s in systems(rest, pool):
        yield s
        yield (((i,), (0, 1)),) + s
    for g in pool:
        if min(g) == i and set(g) <= available:
            for s in systems(available - set(g), pool):
                for f in maps(len(g)):
                    yield ((g, f),) + s


def bitindex(bits):
    return bits @ (1 << np.arange(bits.shape[-1])[::-1])


def table_factory(c, trial):
    labels = c["labels"]
    n = len(labels)
    u = np.array(c["states"][trial])
    state = bitindex(u)
    h = table(c, little_endian=False)
    weights = np.where(u, h, 1 - h).prod(axis=1)
    weights /= weights.sum()

    @lru_cache(None)
    def micro(group):
        """Average exterior inputs per target for causes. Fix them for effects."""
        ids = tuple(labels.index(j) for j in group)
        loc, ext, rows = system.layout(n, ids)
        tc = (weights[rows].sum(axis=0)[None,:,None] * h[:,ids][rows]).sum(axis=1)
        te = h[:,ids][rows[:,ext[state]]]
        return loc[state], tc, te

    @lru_cache(None)
    def column(group, part, f):
        """Binary state and probability of next ON for one target under all source states."""
        _, tc, te = micro(group)
        ids = [group.index(i) for i in part]
        x = system.states(len(group))[:, ids]
        code = np.array(f)[x @ (1 << np.arange(len(part)))]
        on = system.states(len(part))[:, ::-1][np.array(f, dtype=bool)]
        def collapse(t):
            return np.where(on[None,:,:], t[:,ids][:,None,:], 1-t[:,ids][:,None,:]).prod(2).sum(1)
        return code, collapse(tc), collapse(te)

    def tables(s):
        g = tuple(sorted(i for p, f in s for i in p))
        current, tc, te = micro(g)
        if len(g) == len(s):
            return current, tc, te
        a, b, d = map(np.column_stack, zip(*(column(g, p, f) for p, f in s)))
        code = bitindex(a)
        # Uniform interventions over the preimage of each macro state.
        count = np.bincount(code)
        def average(t):
            z = np.zeros((len(count), t.shape[1]))
            np.add.at(z, code, t)
            return z / count[:,None]
        return code[current], average(b), average(d)

    return tables


def phi(current, tc, te):
    """Return (bounded, unbounded) scores from two state-by-node tables."""
    k = tc.shape[1]
    x = system.states(k)
    now = x[current]
    likelihood = np.where(now, tc, 1-tc).prod(axis=1)
    post = likelihood / likelihood.sum()
    future = np.where(x[None,:,:], te[:,None,:], 1-te[:,None,:]).prod(axis=2)
    prob = future[current]
    ic = post * np.log2(len(x)*post)
    ie = prob * np.log2(prob/future.mean(axis=0))
    if k == 1:
        if ic.max() < 1e-13 or ie.max() < 1e-13:
            return 0., 0.
        raw = min(ic.max(), ie.max())
        return min(raw, -log2(post[ic.argmax()]), -log2(prob[ie.argmax()])), raw
    masks, sizes = system.masks(k)
    def cut(t, i, target):
        a = system.cuts(k, i) @ t
        return np.where(target, a, 1-a)[masks, np.arange(k)].prod(axis=1)
    bounded = raw = 0.
    for i in np.nonzero(ic.max()-ic < 1e-13)[0]:
        lc = post[i] * np.log2(likelihood[i] / cut(tc, i, now))
        for j in np.nonzero(ie.max()-ie < 1e-13)[0]:
            le = prob[j] * np.log2(prob[j] / cut(te, current, x[j]))
            loss = np.maximum(0, np.minimum(lc, le))
            normal = loss / sizes
            if normal.min() < 1e-14:
                continue
            val = loss[normal-normal.min() < 1e-14].max()
            raw = max(raw, val)
            bounded = max(bounded, min(val, ic[i], ie[j], -log2(post[i]), -log2(prob[j])))
    return bounded, raw


def key(s):
    return frozenset(i for g, f in s for i in g)


def label(s):
    def name(u):
        g, f = u
        # Orient macro labels to match the reference CSV files (first bit 0).
        digits = "".join(str(i ^ f[0]) for i in f)
        return "".join(map(str,g)) + ("[" + digits + "]" if len(g)>1 else "")
    return '|'.join(name(u) for u in sorted(s, key=lambda u:(len(u[0]),u[0])))


RESULTS = Path(__file__).resolve().parent.parent / 'results'


def rows(name):
    with (RESULTS / (name + '.csv')).open(newline='') as stream:
        return list(csv.DictReader(stream))


def crossed_pair_phi(tables):
    """Structure Phi for the two tied control systems only.

    The present state and the selected cause and effect are both ON ON.
    Each target depends on the other source alone at this grain. Each
    distinction specifies the other unit as both cause and effect. This
    adds one self-relation of equal strength per distinction, with no
    overlap between the two distinctions. The pair splits losslessly.
    """
    now, tc, te = tables
    assert tc.shape == te.shape == (4, 2)
    x = system.states(2)
    # Reorient any complemented macro-unit encoding to ON at this state.
    flip = x[now] == 0
    def align(t):
        r = t[bitindex(x ^ flip)]
        return np.where(flip, 1-r, r)
    tc, te, now = align(tc), align(te), 3
    post = tc.prod(axis=1)
    post /= post.sum()
    effect = np.where(x[None,:,:], te[:,None,:], 1-te[:,None,:]).prod(axis=2)
    assert np.argmax(post * np.log2(4*post)) == now
    assert np.argmax(effect[now] * np.log2(effect[now] / effect.mean(axis=0))) == now
    total = 0.
    for i in range(2):
        j = 1-i
        for t in tc, te:
            for value in (0, 1):
                assert np.ptp(t[x[:,j] == value, i]) < 1e-12
        p = tc[now,i] / (2*tc[:,i].mean())
        cause = p * log2(2*p)
        q = te[now,j]
        future = q * log2(q/te[:,j].mean())
        assert min(cause, future) > 0
        total += 2 * min(cause, future)
    return total


def winners(pairs, tables):
    """Compare overlapping systems, treating scores within 1e-9 as tied."""
    left = [(float(p), s) for p, s, raw in pairs if p > 1e-10]
    raw_scores = {s: raw for p, s, raw in pairs}
    out = []
    while left:
        left.sort(reverse=True)
        top = left[0][0]
        ties = [s for p, s in left if top-p < 1e-9]
        if len(ties)==1:
            w = ties[0]
        elif all(len(s)==1 for s in ties):
            # These tied one-unit structures have a distinction and a
            # self-relation each, both of the uncapped strength.
            w = max(ties, key=raw_scores.get)
        else:
            # Only the all-on control needs the two-unit tie-break.
            big_phi = {s: crossed_pair_phi(tables(s)) for s in ties}
            check = {'2|34[0101]': 1.796196, '3|12[0011]': 1.569841}
            assert set(map(label, ties)) == set(check)
            assert all(abs(v-check[label(s)]) < 5.01e-7 for s,v in big_phi.items())
            print('   Tie on system score. Structure Phi:', ' '.join(
                f'{label(s)}={v:.6f}' for s,v in big_phi.items()))
            w = max(ties, key=big_phi.get)
        rival = next(((p,s) for p,s in left if key(s) & key(w) and s!=w), (0., ()))
        out.append((w, float(top), len(ties), rival[1], float(rival[0])))
        left = [(p,s) for p,s in left if not key(s) & key(w)]
    return out


def score_all(circuit, trial, check_perturbed=False):
    source = 'new_circuit' if circuit=='two_input_chain' else 'original_' + circuit
    ref = [r for r in rows(source) if r['state']==trial]
    groups = {r['admissible_macro_units'] for r in ref}
    assert len(groups)==1
    pool = [tuple(map(int,s)) for s in groups.pop().split()]
    c = CIRCUITS[circuit]
    available = set(c['labels']) - {0}
    tables = table_factory(c, trial)
    scores = {s: phi(*tables(s)) for s in systems(available, pool) if s}
    print(circuit, trial, len(scores), 'systems')
    if circuit=='two_input_chain':
        assert len(scores)==2142
    if circuit=='eight_unit':
        assert len(scores)==20114
    for idx, formula in enumerate(('2026','2023')):
        subref = [r for r in ref if r['formula']==formula]
        if circuit=='two_input_chain':
            best = {}
            for s,v in scores.items():
                a = key(s)
                best[a] = max(best.get(a,0), v[idx])
            larger = sorted(''.join(map(str,sorted(a))) for a,val in best.items()
                if len(a)>2 and val>1e-10 and val>max(v for b,v in best.items() if b<a)+1e-10)
            assert (larger or ['none']) == subref[0]['sets_of_3_or_more_that_beat_all_their_parts'].split()
            for row in rows('pair_scores'):
                if row['trial']!=trial or row['formula']!=formula:
                    continue
                pair = frozenset(map(int,row['pair']))
                subset = {s:val[idx] for s,val in scores.items() if key(s)==pair}
                for count, name in [(2,'micro phi_s'), (1,'one-unit phi_s')]:
                    val, s = max((v,s) for s,v in subset.items() if len(s)==count)
                    assert abs(val-float(row[name]))<5.01e-7
                    if count==1:
                        assert row['mapping'] in label(s)
        for grain in ['micro','selected']:
            mixed = grain=='selected'
            candidates = [(v[idx],s,v[1]) for s,v in scores.items() if mixed or len(s)==len(key(s))]
            run = winners(candidates, tables)
            if mixed and circuit=='two_input_chain' and trial in 'AB':
                assert all(tie==1 for _,_,tie,_,_ in run)
            expected = [r for r in subref if r['grain']==grain]
            supports = {''.join(map(str,sorted(key(s)))) for s,_,_,_,_ in run}
            assert supports=={''.join(sorted(j for u in r['complex'].split('|') for j in u.split('[')[0])) for r in expected}
            if not (mixed and circuit=='six_unit_low_noise'):
                for r, (s,p,tie,other,q) in zip(expected, run, strict=True):
                    assert label(s)==r['complex'] and abs(p-float(r['phi_s']))<5.01e-7
                    if len(s)==1:
                        assert abs(2*scores[s][1]-float(r['Phi']))<5.01e-7
                    if circuit=='two_input_chain':
                        assert abs(q-float(r['rival_phi_s']))<5.01e-7
                        assert label(other)==r['best_overlapping_rival']
            print(' ', formula, grain, ' '.join(f'{label(s)}={p:.6f}' for s,p,_,_,_ in run))
    if check_perturbed and circuit=='two_input_chain' and trial in 'AB':
        for x in (.29, .31):
            # Keep this pool of admissible groups fixed.
            c2 = dict(c, w={**c['w'], (0,2):x})
            t2 = table_factory(c2,trial)
            changed = {s: phi(*t2(s)) for s in scores}
            for idx in (0, 1):
                for mixed in (False, True):
                    won = winners([(v[idx],s,v[1]) for s,v in changed.items() if mixed or len(s)==len(key(s))], t2)
                    target = ['23','45'] if trial=='A' else ['12','34','56']
                    assert [''.join(map(str,sorted(key(s)))) for s,p,_,_,_ in won] == target
            print(f'  input factor {x}, same group pool and winning supports')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--anc', required=True, help="Directory containing the manuscript's system.py")
    parser.add_argument('--perturb', action='store_true', help='Also try .29 and .31 in A and B with the original group pool.')
    parser.add_argument('names', nargs='*', help='Circuit keys from circuits.py. Default: two_input_chain')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Run without -O so checks remain enabled.')
    sys.path.insert(0, args.anc)
    import system
    for name in args.names or ['two_input_chain']:
        for trial in CIRCUITS[name]['states']:
            score_all(name, trial, args.perturb)
    print('PASS. Two-input-chain winners, scores and highest remaining rivals matched where requested.')
    print('The original circuits use more maps here than the supplied family search.')
    print('Their winning supports agree. Individual maps and scores can differ, especially in the low-noise case.')
