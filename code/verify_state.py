"""The six-unit chain, with optional checks for two additional sizes."""
import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from system import candidate, fmt, masks, select, states

def model(n, mode):
    assert n >= 4 and n%2 == 0
    if mode == 'plain':
        return .95, .5, np.r_[.92,np.linspace(.90,.91,n-2)]
    assert mode == 'fast'
    d = 1/(100*n)
    return 1-d, d, np.r_[1-1.5*d,np.linspace(1-2*d,1-d,n-2)]

def tables(n, mode):
    x = states(n)
    q,a,b = model(n, mode)
    h = np.full(x.shape, q)
    h[:,1:] *= a**(1-x[:,:-1])
    h[:,:-1] *= b**(1-x[:,1:])
    full = np.where(x[None,:,:], h[:,None,:], 1-h[:,None,:]).prod(2)
    assert np.allclose(full.sum(1), 1, rtol=0, atol=1e-13)
    return x,h,full

def compute(n,mode):
    x,h,tpm=tables(n,mode)
    allon=(1<<n)-1
    flipped=(1<<(n-1))-1
    starts=[allon,flipped]
    allsets=[s for k in range(1,n+1) for s in combinations(range(n),k)]
    final=(n-2,n-1)
    membership=np.zeros(1<<n)
    labels=[]
    pairs=[]
    results=[]
    shared={}
    for u in (range(1<<n) if n==6 else starts):
        w=tpm[:,u]/tpm[:,u].sum()
        scores={}
        scores_old={}
        for s in allsets:
            val,raw,tc,te=candidate(n,h,u,w,s)
            scores[s]=val
            scores_old[s]=raw
            if s[-1]-s[0]+1!=len(s):
                assert val<1.e-12
            if u in starts:
                if s[0]>=3:
                    prev=shared.setdefault(s,(tc,te))
                    for z,z0 in zip((tc,te),prev):
                        np.testing.assert_allclose(z,z0,rtol=0,atol=1e-13)
                results.append([mode,n,fmt(x[u]-1),fmt(s),val,raw])
        chosen=select(scores)
        membership[u]=final in chosen
        labels.append([mode,n,fmt(x[u]-1),' '.join(map(fmt,chosen)),int(membership[u])])
        if u in starts:
            expected=[(i,i+1) for i in range(int(x[u,0]),n-1,2)]
            assert chosen==expected and select(scores_old)==expected
            print(mode,n,fmt(x[u]-1),[fmt(s) for s in chosen],
                  [round(scores[(j,j+1)],10) for j in range(n-1)],flush=True)
            pairs.append((u,[scores[(j,j+1)] for j in range(n-1)]))
    phi=[dict(pairs)[u] for u in starts]
    assert abs(phi[0][-1]-phi[1][-1])<1e-13
    q,a,b=model(n,mode)
    dist=np.eye(1<<n)[starts]
    rows=[]
    for t in range(n+2):
        p=dist@x
        delta=p[0]-p[1]
        assert np.all(np.abs(delta[t+1:])<1e-13)
        if t<n:
            low=(q*(1-a))**t * b[1:t+1].prod()
            assert delta[t]>=low-1.e-13 and delta[t]>0
            if mode=='fast':
                assert delta[t]>.96
        row={'t':t,'on':p[0].clip(0,1).tolist(),'off':p[1].clip(0,1).tolist()}
        if n==6:
            m=dist@membership
            row.update(mOn=float(m[0]),mOff=float(m[1]))
        rows.append(row)
        dist=dist@tpm
    if n==6:
        if mode=='plain':
            np.testing.assert_allclose(phi[0][1:],phi[1][1:],atol=1e-13,rtol=0)
            np.testing.assert_allclose(phi,[[.020449,.025965,.025034,.024107,.023186],
                                           [.029373,.025965,.025034,.024107,.023186]],atol=5e-7,rtol=0)
            assert abs(rows[4]['on'][4]-rows[4]['off'][4]-.0499274086)<1e-10
            assert abs(rows[5]['on'][5]-rows[5]['off'][5]-.0237155191)<1e-10
        else:
            assert phi[1][1]==0 and abs(phi[0][1]-.0012032522)<1e-10
            assert round(rows[2]['mOn']*100,2)==.82 and round(rows[2]['mOff']*100,2)==99.01
            assert round((1+rows[5]['on'][5]-rows[5]['off'][5])*50,2)==99.17
    return dict(phi=phi,rows=rows),results,labels

def write_csv(path,columns,rows):
    with open(path,'w',newline='') as f:
        w=csv.writer(f)
        w.writerow(columns.split())
        w.writerows(rows)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra", action="store_true", help="Also evaluate lengths 4 and 8.")
    args = parser.parse_args()
    details=[]
    labels=[]
    curves=[]
    data={}
    # For N=100, use the bound in the optional anc/extensions.tex.
    n=100
    q,a,b=model(n,'fast')
    floor=(1+(q*(1-a))**(n-1)*b[1]**(n-2))/2
    assert floor>.98
    print('N=100, lower bound at step 99',floor)
    for n in ((4, 6, 8) if args.extra else (6,)):
        for mode in ('plain','fast'):
            d, scores, choices = compute(n,mode)
            details.extend(scores)
            labels.extend(choices)
            if n==6:
                data[mode]=d
            for r in d['rows']:
                for j,(p1,p0) in enumerate(zip(r['on'],r['off'])):
                    curves.append([mode,n,r['t'],j+1,p1,p0,0. if j>r['t'] else p1-p0])
        counts=sum(len(masks(len(s))[1]) for k in range(2,n+1)
                   for s in combinations(range(n),k))
        print('N',n,'sets',2**n-1,'directed partitions per full state',counts)
    write_csv('candidates.csv','mode N state units phi uncapped',details)
    write_csv('membership.csv','mode N state complexes final_pair',labels)
    write_csv('propagation.csv','mode N time unit p_on_if_1 p_on_if_0 difference',curves)
    Path('six.json').write_text(json.dumps(data,indent=2)+'\n')

if __name__=='__main__':
    main()
