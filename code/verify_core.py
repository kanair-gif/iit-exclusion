"""Loop model and distinctions used by verify_contrast.py."""
from itertools import combinations
from math import log2

import numpy as np

from system import fmt, states

def table(stored=False):
    """h[x,i] is the probability that i turns on at the next update."""
    X=states(7)
    if not stored:
        h=np.full(X.shape,.95)
        h[:,1:] *= .5**(1-X[:,:-1])
        h[:,:3] *= np.array([.92,.90,.91])**(1-X[:,1:4])
        h[:,3] *= .92**(1-X[:,6])
        h[:,4] *= .98**(1-X[:,6])
    else:
        d=1e-7
        h=np.full(X.shape,1-d)
        h[:,0]=X[:,0]
        h[:,1]*=(1-d*(1+15*X[:,0]))**(1-X[:,2])
        h[:,2:] *= .5**(1-X[:,1:-1])
        h[:,2]*=(1-4*d)**(1-X[:,3])
        h[:,3]*=(1-3*d)**(1-X[:,6])
        h[:,4]*=(1-d)**(1-X[:,6])
    full=np.where(X[None,:,:],h[:,None,:],1-h[:,None,:]).prod(2)
    assert np.allclose(full.sum(1),1,atol=1.e-13,rtol=0)
    return X,h,full

def singleton(tc,te,ids,unit,causal):
    """All purviews for a singleton ON mechanism. The cut removes every input.
    Each target is averaged separately. Only all-positive winners are used.
    Outputs include the second-best purview score as a margin check."""
    k=len(ids)
    z=states(k)
    j=ids.index(unit)
    if causal:
        cur=tc.prod(1)
        p=cur/cur.sum()
        sys=p*np.log2(len(p)*p)
    else:
        P=np.where(z[None,:,:],te[:,None,:],1-te[:,None,:]).prod(2)
        sys=P[-1]*np.log2(P[-1]/P.mean(0))
    assert sys.argmax()==len(z)-1 and np.sort(sys)[-2]<sys[-1]-1e-10
    vals=[]
    for r in range(1,k+1):
        for pur in combinations(range(k),r):
            y=states(r)
            if causal:
                raw=np.array([tc[(z[:,pur]==v).all(1),j].mean() for v in y])
                post=raw/raw.sum()
                value=post*np.log2((1<<r)*post)
            else:
                conditional=te[z[:,j]==1][:,pur].mean(0)
                baseline=te[:,pur].mean(0)
                prob=np.where(y,conditional,1-conditional).prod(1)
                cut=np.where(y,baseline,1-baseline).prod(1)
                value=prob*np.log2(prob/cut)
                # Select the state using the unconstrained mixture of rows.
                # Its maximisers also maximise the loss under the full cut
                # in these examples, including the two outputs of unit 7.
                avg=te[z[:,j]==0][:,pur].mean(0)
                mix=(prob+np.where(y,avg,1-avg).prod(1))/2
                info=prob*np.log2(prob/mix)
                if unit in (4,5):
                    assert np.allclose(mix,cut,rtol=0,atol=1e-14)
                assert value.max()-value[info.argmax()] < 1.e-13
            vals.append((value.max(),tuple(ids[a] for a in pur),value))
    vals.sort(key=lambda a:-a[0])
    score,subset,raw=vals[0]
    assert np.argmax(raw)==len(raw)-1 and np.sort(raw)[-2]<score-1.e-12
    assert score>vals[1][0]+1e-12
    return fmt(subset),float(score),float(vals[1][0])

def loop_summary(tc, te, s, key, fd, fr, stored=False):
    """Singleton mechanisms and all pairs for one loop in any network.
    The tuple s uses zero-based indices for the seven labels 1 through 7.
    The second field of key always gives the state of unit 1.
    """
    on = key[1]
    entries = {}
    expected = ({4: ("7", "5"), 5: ("4", "6"), 6: ("5", "7"),
                 7: ("6", "4")} if len(s) == 4 else
                {5: ("7", "6"), 6: ("5", "7"), 7: ("6", "5")})
    selected = int(len(s) == (4 if on else 3))
    for j in ((4,5) if stored else s):
        c,sc_c,second_c=singleton(tc,te,s,j,True)
        e,sc_e,second_e=singleton(tc,te,s,j,False)
        assert (c,e) == expected[j+1]
        if not stored and j in (4,5):
            expected_c = (log2(2/1.98)/1.98 if c == "7"
                          else (2/3)*log2(4/3))
            expected_e = .95*log2(4/3)
            assert abs(sc_c - expected_c) < 1e-13
            assert abs(sc_e - expected_e) < 1e-13
        d=min(sc_c,sc_e)
        fd.writerow([*key,j+1,c,e,sc_c,sc_e,d,
                     second_c,second_e,selected])
        assert not (set(c) & set(e))  # no self-relation
        entries[j+1] = (set(c+e), d)
    # For congruent all-on states, the union of all relation
    # faces is the intersection of the two purview unions.
    pairs = {}
    for i,j in combinations(entries,2):
        (A,da), (B,db) = entries[i], entries[j]
        overlap = A & B
        rel = len(overlap) * min(da/len(A), db/len(B))
        pairs[i,j] = rel
        fr.writerow([*key,i,j,''.join(sorted(A)),
                     ''.join(sorted(B)),''.join(sorted(overlap)),
                     rel,selected])
        if (i,j)==(5,6):
            assert overlap == ({"7"} if len(s)==3 else set())
    # No larger family can share a specified unit if every triple fails.
    for i,j,k in combinations(entries,3):
        assert not entries[i][0] & entries[j][0] & entries[k][0]
    if not stored:
        expected_pairs = ({(4,6),(5,7)} if len(s)==4 else
                          {(5,6),(5,7),(6,7)})
        assert {pair for pair,wgt in pairs.items() if wgt>0} == expected_pairs
    return (entries[5][1], entries[6][1], pairs[5,6])
