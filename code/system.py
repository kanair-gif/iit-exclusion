"""System scores for the binary networks used in the paper.

Unit indices in tuples start at 0. Labels in files start at 1. Transition
probabilities concern a single update. The only singletons passed to
candidate() have no self-input. These routines make no search over grains.
"""
from functools import lru_cache
from itertools import product
from math import log2

import numpy as np

if not __debug__:
    raise RuntimeError("Run without -O to keep the numerical checks enabled.")

@lru_cache(None)
def states(n):
    return np.array(list(product((0,1), repeat=n)))

@lru_cache(None)
def masks(k):
    """Enumerate directed partitions, removing duplicates.
    Each row of M codes, for each target, which input bits are severed.
    h includes potential connections, whether present or absent."""
    out=set()
    def rec(ids,m):
        if len(ids)<k:
            for j in range(m+1):
                rec(ids+[j],max(m,j+1))
        elif m>=2:
            for d in product((1,2,3),repeat=m):
                out.add(tuple(sum(1<<j for j,l in enumerate(ids)
                            if l!=h and (d[h]&1 or d[l]&2)) for h in ids))
    rec([],0)
    M=np.asarray(sorted(out),dtype=int)
    return M, np.array([i.bit_count() for i in range(1<<k)])[M].sum(1)

@lru_cache(None)
def cuts(k, obs):
    """Row m averages all input states compatible with obs except for bits cut by m."""
    A=states(k)
    mismatches = (A!=A[obs])@(1<<np.arange(k))
    avg = (mismatches[None,:] & ~np.arange(2**k)[:,None])==0
    return avg/avg.sum(1,keepdims=True)

@lru_cache(None)
def layout(n,ids):
    ext = [j for j in range(n) if j not in ids]
    k = len(ids)
    loc = states(n)[:,ids]@(1<<np.arange(k)[::-1])
    out = states(n)[:,ext]@(1<<np.arange(n-k)[::-1])
    order = np.argsort(loc*(1<<(n-k))+out).reshape(1<<k,-1)
    return loc,out,order

def candidate(n, h, u, w, ids):
    """u is current full-state index. w is the full past posterior."""
    k = len(ids)
    loc,out,order = layout(n,ids)
    A = states(k)
    current = loc[u]
    # Average exterior causes for each target separately. Fix present exterior for effects.
    tc = (h[:,ids][order] * w[order].sum(0)[None,:,None]).sum(1)
    te = h[:,ids][order[:,out[u]]]
    obs = A[current]
    c_joint = np.where(obs,tc,1-tc).prod(1)
    post = c_joint/c_joint.sum()
    E = np.where(A[None,:,:],te[:,None,:],1-te[:,None,:]).prod(2)
    future = E[current]
    ic = post*np.log2(post*(1<<k))
    ie = future*np.log2(future/E.mean(0))
    if k==1:
        assert abs(ic.max()) < 1e-10 and abs(ie.max()) < 1e-10
        return 0.,0.,tc,te
    M,sizes=masks(k)
    def cut_product(U,i,target):
        avg=cuts(k,i)@U
        return np.where(target,avg,1-avg)[M,np.arange(k)].prod(1)
    top=uncapped=0.
    # If intrinsic information ties, keep the largest resulting irreducibility.
    for i in np.flatnonzero(ic.max()-ic<1.e-13):
        Ccut = cut_product(tc,i,obs)
        lc = post[i]*np.maximum(0.,np.log2(c_joint[i]/Ccut))
        for j in np.flatnonzero(ie.max()-ie<1.e-13):
            Ecut = cut_product(te,current,A[j])
            le = future[j]*np.maximum(0.,np.log2(future[j]/Ecut))
            loss = np.minimum(lc,le)
            normalized=loss/sizes
            lstar=loss[normalized-normalized.min()<1e-14].max()
            # No nonzero result is assigned to a system admitting a zero cut.
            if normalized.min() < 1.e-17:
                lstar=0.
            cap=min(ic[i],ie[j],-log2(post[i]),-log2(future[j]))
            top=max(top,min(lstar,cap))
            uncapped=max(uncapped,lstar)
    return float(top),float(uncapped),tc,te

def select(scores):
    remaining={s:v for s,v in scores.items() if v>1.e-12}
    chosen=[]
    while remaining:
        s=max(remaining,key=remaining.get)
        for t,v in remaining.items():
            if t!=s and not set(s).isdisjoint(t):
                assert remaining[s]-v>1.e-13,(remaining[s],s,v,t)
        chosen.append(s)
        remaining={t:v for t,v in remaining.items() if set(s).isdisjoint(t)}
    return chosen

def fmt(s):
    return ''.join(str(i+1) for i in s)
