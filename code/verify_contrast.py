"""The eight-unit example. Use "python -B verify_contrast.py" to run it alone.

Unit 0 has no inputs. It belongs to no positively integrated candidate.
The remaining 127 candidates are evaluated separately for each preparation,
weighting of past exterior states and input coefficient b.
"""
import csv
from contextlib import ExitStack
from fractions import Fraction as F
from itertools import combinations

import numpy as np

from check_echo import all_histories, integer_table
from system import candidate, fmt, masks, select, states
from verify_core import loop_summary, table


Q, HALF = F(19,20), F(1,2)
# The first bit represents unit 0. In A this unit is off. In B unit 1 is off.
STARTS = {"both_on":255, "A":127, "B":191}
CANDIDATES = [s for k in range(1,8) for s in combinations(range(1,8),k)]
LOOPS = ((4,5,6,7), (5,6,7))


def backgrounds(t, u):
    n = len(t)
    return {"IIT": t[:,u] / t[:,u].sum(), "clamp": np.eye(n)[u],
            "uniform": np.full(n, 1/n)}


def seven_unit_reference():
    """With each exterior weighting, compare the loops to the basic circuit."""
    _, h, t = table()
    ref = {}
    for u in (63,127):
        for mode,w in backgrounds(t,u).items():
            for s in LOOPS:
                ids = tuple(i-1 for i in s)
                _, _, tc, te = candidate(7,h,u,w,ids)
                a, z = ref.setdefault((mode,s), (tc,te))
                assert max(abs(a-tc).max(), abs(z-te).max()) < 1e-13
    return ref


def eight_unit_model(b):
    x = states(8)
    _, h7, _ = table()
    h = np.column_stack([np.full(256,float(Q)),np.tile(h7,(2,1))])
    h[:,2] *= float(b)**(1-x[:,0])
    t = np.where(x[None,:,:],h[:,None,:],1-h[:,None,:]).prod(axis=2)
    assert abs(t.sum(axis=1)-1).max() < 1e-13
    return h,t


def check_pulses(matrix, base, writer):
    """Compare every three-step record in both circuits using exact integers."""
    m7, base7 = integer_table()
    for test in (0,1):
        a = all_histories(matrix,1,test)
        z = all_histories(matrix,0,test)
        assert a == z and sum(a) == base**3 and min(a)>0
        h7 = all_histories(m7,1,test)
        assert h7 == all_histories(m7,0,test)
        assert all(u*base7**3 == v*base**3 for u,v in zip(a,h7))
        # X6(1), X7(2), X5(3) in the nine-bit record X567(1:3).
        probs = [F(sum(v for i,v in enumerate(a) if i & (1<<j)),base**3)
                 for j in (7,3,2)]
        writer.writerow([test, *map(str,probs), *map(float,probs)])
    print("Each pulse gives the same 512 exact history probabilities in both circuits.")


def arrival_curve(matrix, base, initial):
    """Propagate all states without a probe and read only X5 at each step."""
    weights = [int(i==initial) for i in range(len(matrix))]
    cols = list(zip(*matrix))
    probabilities = []
    for t in range(1,5):
        weights = [sum(x*y for x,y in zip(weights,col)) for col in cols]
        assert sum(weights)==base**t
        probabilities.append(F(sum(v for i,v in enumerate(weights) if i & 4),base**t))
    return probabilities


def compare_arrivals(m,base,writer):
    curves = {p:arrival_curve(m,base,u) for p,u in STARTS.items()}
    both,a,z = [curves[p] for p in ("both_on","A","B")]
    assert a == z and a[:3] == both[:3] and a[3] < both[3]
    m7,base7 = integer_table()
    assert both == arrival_curve(m7,base7,127)
    assert a == arrival_curve(m7,base7,63)
    gap = both[3]-a[3]
    for prep,curve in curves.items():
        for t,(p,ref) in enumerate(zip(curve,both),1):
            writer.writerow([prep, format(STARTS[prep],'08b'), t,
                             str(p),float(p),str(ref-p),float(ref-p)])
    print("X5 at step 4, both on versus A or B:",float(both[3]),float(a[3]),
          "gap",gap,float(gap))


def compare_rows(b, h, t, out):
    m, base = integer_table(b)
    assert np.max(np.abs(np.array(m,dtype=float)/float(base)-t)) < 1e-14
    distances = []
    for tail in range(64):
        u, v = 64+tail, 128+tail
        a, z = m[u], m[v]
        tv = F(sum(abs(i-j) for i,j in zip(a,z)),2*base)
        # Only the input to 2 can depend on which of 0 or 1 is off.
        # Unit 3 is the second bit of the six-bit tail.
        scale = Q * (1 if tail & 16 else F(9,10))
        assert tv == scale*abs(b-HALF)
        if b == HALF:
            assert a == z and np.array_equal(t[u],t[v])
        distances.append(tv)
        out["rows"].writerow([float(b),format(tail,'06b'),int(a==z),str(tv),
                              float(tv),float((1+tv)/2)])
    upper = max(distances)
    assert upper == distances[-1] == Q*abs(b-HALF)
    for x0,x1 in ((0,0),(0,1),(1,0),(1,1)):
        initial = x0*128 + x1*64 + 63
        p2 = Q*(1 if x0 else b)*(1 if x1 else HALF)
        assert abs(float(p2)-h[initial,2])<1e-14
        assert F(sum(a for j,a in enumerate(m[initial]) if j & 32),base)==p2
        p_on = Q**7*p2
        assert F(m[initial][-1],base)==p_on
        # Supply a fair input on the 1 -> 2 edge only. No other target reads 1.
        # Compare the mixture of transition rows to the direct calculation.
        cut = F(sum(m[initial][j]+m[initial^64][j] for j in range(256)
                    if j & 32),2*base)
        assert cut==Q*(1 if x0 else b)*(1+HALF)/2
        if b == HALF and x0!=x1:
            assert cut == (F(57,160) if x0==0 else F(57,80))
        out["inputs"].writerow([float(b),x0,x1,str(p2),float(p2),str(p_on),
                                float(p_on),str(cut),float(cut)])
    if b == HALF:
        assert F(m[127][255],base)==F(m[191][255],base)==Q**8/2
        print("Probability of all on after one update:", Q**8/2, float(Q**8/2))
        check_pulses(m,base,out["pulse"])
        compare_arrivals(m,base,out["arrival"])
    print("b =",float(b),"maximum TV =",float(upper),
          "single-trial accuracy bound =",float((1+upper)/2))


def verify(b, ref, out):
    h,t = eight_unit_model(b)
    compare_rows(b,h,t,out)
    for prep,u in STARTS.items():
        x1 = int(states(8)[u,1])
        expected = ([(2,3),(4,5,6,7)] if x1 else [(1,2),(3,4),(5,6,7)])
        comparisons = []
        for mode,w in backgrounds(t,u).items():
            scores, raw = {}, {}
            for s in CANDIDATES:
                a, r, tc, te = candidate(8,h,u,w,s)
                scores[s], raw[s] = a,r
                if s in LOOPS:
                    prev_c, prev_e = ref[mode,s]
                    gap = max(abs(tc-prev_c).max(), abs(te-prev_e).max())
                    assert gap < 1e-13
                    ids = tuple(i-1 for i in s)
                    key = [float(b),x1,prep,mode,fmt(ids)]
                    d5,d6,rel = loop_summary(tc,te,ids,key,
                                             out["distinctions"],out["relations"])
                    assert abs(rel-(0 if len(s)==4 else .0036615074987664)) < 1e-13
                    if s==expected[-1]:
                        selected_row = [*key, d5,d6,rel]
            winners = select(scores)
            assert select(raw)==winners==expected
            for s in CANDIDATES:
                name = ''.join(map(str,s))
                out["scores"].writerow([float(b),x1,prep,mode,name,scores[s],
                                         raw[s],int(s in winners)])
            comparisons.append(list(scores.values()))
            ordered = " ".join(''.join(map(str,s)) for s in winners)
            out["summary"].writerow([*selected_row,ordered,format(u,'08b')])
            if mode=="IIT":
                print(" ",prep,format(u,'08b'),ordered,"p2",h[u,2],
                      "relation",selected_row[-1])
        assert np.ptp(comparisons, axis=0).max() < 1e-12


def main():
    total = sum(len(masks(len(s))[1]) for s in CANDIDATES if len(s)>1)
    assert (len(CANDIDATES),total)==(127,145524)
    print(len(CANDIDATES),"candidates and",total,"cuts per preparation and weighting")
    common = "b x1 preparation background candidate "
    header = {
        "inputs": "b x0 x1 p2_exact p2 p_all_on_exact p_all_on p2_cut_exact p2_cut",
        "arrival": "preparation x0_to_x7 step p5_exact p5 gap_to_both_on_exact gap_to_both_on",
        "rows": "b x2_to_x7 equal_rows tv_exact tv accuracy_bound",
        "pulse": "test5 p6_t1_exact p7_t2_exact p5_t3_exact p6_t1 p7_t2 p5_t3",
        "summary": common+"phi_d5 phi_d6 phi_r56 selection_order x0_to_x7",
        "scores": common+"phi_s raw selected",
        "distinctions": common+"mechanism cause effect phi_c phi_e phi_d second_c second_e selected",
        "relations": common+"i j purviews_i purviews_j common phi_r selected",
    }
    with ExitStack() as stack:
        out = {}
        for name, fields in header.items():
            stream = stack.enter_context(open("eight_"+name+".csv","w",newline=""))
            out[name] = csv.writer(stream)
            out[name].writerow(fields.split())
        ref = seven_unit_reference()
        for b in (HALF,F(49,100),F(51,100)):
            verify(b,ref,out)
    print("PASS. The eight-unit comparison and sensitivity checks agree.")


if __name__ == "__main__":
    main()
