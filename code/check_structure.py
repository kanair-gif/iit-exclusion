"""Check the two candidate structures and all 64 local edge commands.

Run after verify_contrast.py. The structural calculations read that program's
CSV files. The edge experiment uses exact rational transition probabilities,
independently of the structural calculations. Run in the same working directory as verify_contrast.py.
"""
import csv
from collections import defaultdict
from fractions import Fraction as F
from itertools import combinations, product
from math import fsum, log2, prod
from pathlib import Path

from check_echo import integer_table

if not __debug__:
    raise RuntimeError('Run without -O to keep the checks enabled.')

HERE = Path.cwd()
B_VALUES = ('0.5', '0.49', '0.51')
STARTS = {'both_on': '11111111', 'A': '01111111', 'B': '10111111'}
LOOPS = ('4567', '567')
KEY = 'b x1 preparation background'.split()
Q = F(19, 20)
# (source, target) -> factor applied when the transmitted bit is OFF.
LOCAL = {(4, 3): F(91, 100), (4, 5): F(1, 2), (5, 6): F(1, 2),
         (6, 7): F(1, 2), (7, 4): F(92, 100), (7, 5): F(98, 100)}


def records(label):
    result = defaultdict(list)
    with (HERE / f'eight_{label}.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            result[tuple(row[k] for k in KEY)].append(row)
    return result


def check_close(x, y):
    assert abs(float(x) - float(y)) < 1e-12, (x, y)


def winners(rows, column):
    # Independent descending scan of the 127 system scores. Ties between
    # overlapping winners are checked when generating the scores.
    assert len(rows) == len({row['candidate'] for row in rows}) == 127
    chosen, used = [], set()
    for row in sorted(rows, key=lambda r: -float(r[column])):
        s = row['candidate']
        if float(row[column]) > 1e-12 and used.isdisjoint(s):
            chosen.append(s)
            used.update(s)
    assert set(chosen) == {r['candidate'] for r in rows if int(r['selected'])}
    return chosen


def check_splits(units):
    """Find a lossless split for each nonsingleton mechanism in these loops.

    If two parts have disjoint internal targets, every effect purview can be
    split along those targets. The same argument works for sources on the
    cause side. This uses the factorisation in the paper and is specific to
    these candidates. It is not a general mechanism-partition algorithm.
    """
    targets = {i: {j for j in units if (i, j) in LOCAL} for i in units}
    sources = {j: {i for i in units if (i, j) in LOCAL} for j in units}
    for size in range(2, len(units) + 1):
        for group in combinations(units, size):
            # Every group here admits a split with a singleton on one side.
            assert any(all(side[i].isdisjoint(side[j]) for j in group if j != i)
                       for side in (targets, sources) for i in group), group


def structure(s, ds, rs, selected):
    units = tuple(map(int, s))
    check_splits(units)
    assert len(ds) == len(units) and len(rs) == len(units)*(len(units)-1)//2
    assert all(int(r['selected']) == selected for r in ds + rs)
    assert sorted(int(d['mechanism']) for d in ds) == list(units)
    purviews, strength = {}, {}
    for d in ds:
        i, c, e = (int(d[k]) for k in ('mechanism', 'cause', 'effect'))
        assert c in units and e in units and c != e  # no self-relation
        purviews[i] = {c, e}  # all specified states are ON
        # Independent one-input formula for each winning singleton purview.
        # Cause likelihoods normalise away constant exterior factors. In the
        # effect, each other internal input is averaged over a fair bit.
        a, h = LOCAL[c, i], LOCAL[i, e]
        pc = log2(2/(1+a))/(1+a)
        pe = Q * prod((1+v)/2 for (j, k), v in LOCAL.items()
                      if k == e and j in units and j != i) * log2(2/(1+h))
        check_close(d['phi_c'], pc)
        check_close(d['phi_e'], pe)
        assert pc > float(d['second_c']) and pe > float(d['second_e'])
        strength[i] = min(pc, pe)
        check_close(d['phi_d'], strength[i])
        if i == 6:
            assert (c, e) == (5, 7)
    # A larger family can only overlap if some triple does.
    assert all(not set.intersection(*triple) for triple in combinations(purviews.values(), 3))
    pairs = {(int(r['i']), int(r['j'])): r for r in rs}
    assert set(pairs) == set(combinations(units, 2))
    relations = {}
    for (i, j), r in pairs.items():
        a, b = purviews[i], purviews[j]
        common = a & b
        for name, values in [('purviews_i', a), ('purviews_j', b), ('common', common)]:
            assert r[name] == ''.join(map(str, sorted(values)))
        pr = len(common) * min(strength[i]/len(a), strength[j]/len(b))
        check_close(r['phi_r'], pr)
        if pr > 0:
            relations[i, j] = pr
    dsum, rsum = fsum(strength.values()), fsum(relations.values())
    phi = dsum + rsum
    incident = {i: {pair: v for pair, v in relations.items() if i in pair} for i in units}
    # Mayner, Juel & Tononi, arXiv:2412.21111v1, Eqs. (3)-(4).
    share = {i: strength[i] + fsum(v/len(pair) for pair, v in incident[i].items())
             for i in units}
    check_close(fsum(share.values()), phi)
    context = fsum(incident[6].values())
    partners = sorted(i+j-6 for i, j in incident[6])
    assert partners == ([4] if s == '4567' else [5, 7])
    return [len(ds), len(relations), dsum, rsum, phi, 5, 7, strength[6],
            ' '.join(map(str, partners)), *(incident[6].get(tuple(sorted((j, 6))), 0.)
                                            for j in (4, 5, 7)),
            context, strength[6] + context, share[6]]


def check_structures():
    scores, distinctions, relations, summary = map(records, ['scores', 'distinctions', 'relations', 'summary'])
    keys = [(b, x[1], prep, mode) for b in B_VALUES for prep, x in STARTS.items()
            for mode in ('IIT', 'clamp', 'uniform')]
    assert all(set(t) == set(keys) for t in (scores, distinctions, relations, summary))
    fields = ('candidate selected phi_s n_distinctions n_relations sum_phi_d sum_phi_r '
              'structure_Phi cause6 effect6 phi_d6 partners6 phi_r46 phi_r56 phi_r67 '
              'incident_sum6 fold_component_sum6 fold_contribution6').split()
    reference = {}
    with (HERE / 'eight_structure.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(KEY + fields)
        for key in keys:
            selected = winners(scores[key], 'phi_s')
            assert selected == winners(scores[key], 'raw')
            row, = summary[key]
            assert selected == row['selection_order'].split()
            assert set(selected).intersection(LOOPS) == {row['candidate']}
            for s in LOOPS:
                score, = [r for r in scores[key] if r['candidate'] == s]
                ds = [d for d in distinctions[key] if d['candidate'] == s]
                rs = [r for r in relations[key] if r['candidate'] == s]
                chosen = int(s in selected)
                values = structure(s, ds, rs, chosen)
                assert values == reference.setdefault(s, values)
                writer.writerow([*key, s, chosen, score['phi_s'], *values])
    for s, values in reference.items():
        print(s, dict(zip(fields[3:], values)))
    print('PASS. Both candidates checked in all', len(keys), 'conditions.')


def transition(x, b, command):
    """Independently set each outgoing local bit before the first update."""
    remote = {(2, 1): F(92, 100), (0, 2): b, (1, 2): F(1, 2),
              (3, 2): F(9, 10), (2, 3): F(1, 2), (3, 4): F(1, 2)}
    p = [Q] * 8
    for (i, j), gain in remote.items():
        if x[i] == '0':
            p[j] *= gain
    for ((i, j), gain), bit in zip(LOCAL.items(), command):
        if not bit:
            p[j] *= gain
    # Expand the joint law in binary order using a common integer denominator.
    mass, base = [1], 1
    for prob in p:
        a, d = prob.numerator, prob.denominator
        mass = [v*w for v in mass for w in (d-a, a)]
        base *= d
    assert len(mass) == 256 and sum(mass) == base
    return p, mass, base


def check_edges():
    with (HERE / 'eight_edges.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['b', *(f'bit_{i}_to_{j}' for i, j in LOCAL), 'unit_consistent',
                         'p2_A', 'p2_B', *(f'p{j}' for j in range(3, 8)),
                         'n_joint_entries', 'n_unequal', 'tv_exact', 'tv'])
        for value in B_VALUES:
            b = F(value)
            table, den = integer_table(b)
            consistent_count = 0
            for bits in product((0, 1), repeat=len(LOCAL)):
                wires = dict(zip(LOCAL, bits))
                coherent = wires[4, 3] == wires[4, 5] and wires[7, 4] == wires[7, 5]
                consistent_count += coherent
                p, a, da = transition(STARTS['A'], b, bits)
                q, z, dz = transition(STARTS['B'], b, bits)
                assert p[:2]+p[3:] == q[:2]+q[3:]
                assert p[7] == (Q if wires[6, 7] else F(19, 40))
                assert p[5] == (Q if wires[7, 5] else F(931, 1000)) * (1 if wires[4, 5] else F(1, 2))
                if coherent:
                    # These 16 commands are also ordinary unit overwrites.
                    tail = ''.join(str(wires[ij]) for ij in [(4, 3), (5, 6), (6, 7), (7, 4)])
                    for prep, mass, base in [('A', a, da), ('B', z, dz)]:
                        ref = table[int(STARTS[prep][:4] + tail, 2)]
                        assert all(v*den == w*base for v, w in zip(mass, ref))
                difference = [abs(v*dz-w*da) for v, w in zip(a, z)]
                tv = F(sum(difference), 2*da*dz)
                unequal = sum(v != 0 for v in difference)
                assert tv == Q*abs(b-F(1, 2))
                assert unequal == (0 if b == F(1, 2) else 256)
                writer.writerow([value, *bits, int(coherent), p[2], q[2], *p[3:],
                                 len(a), unequal, tv, float(tv)])
            assert consistent_count == 16
            print(f'PASS. b={b}, all 64 commands × 256 joint outcomes, TV={tv}.')


if __name__ == '__main__':
    check_structures()
    check_edges()
