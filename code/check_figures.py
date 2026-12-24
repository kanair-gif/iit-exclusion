"""Independently sum exact trajectory weights for both six-unit chain variants."""
import csv, json
from fractions import Fraction as F
from math import lcm,prod
from itertools import product
from pathlib import Path

def exact(mode, selected):
    if mode=='plain':
        q,a,first,lo,hi=F(95,100),F(1,2),F(92,100),F(9,10),F(91,100)
    else:
        d=F(1,600)
        q,a,first,lo,hi=1-d,d,1-3*d/2,1-2*d,1-d
    b=[first]+[lo+j*(hi-lo)/3 for j in range(4)]+[1]
    states=[''.join(z) for z in product('01',repeat=6)]
    def prob(x):
        return [q*(a if i and x[i-1]=='0' else 1)*(b[i] if i<5 and x[i+1]=='0' else 1) for i in range(6)]
    db=lcm(*[v.denominator for x in states for v in prob(x)])
    matrix=[]
    for x in states:
        p=[int(db*v) for v in prob(x)]
        row=[prod(p[i] if s=='1' else db-p[i] for i,s in enumerate(y)) for y in states]
        assert sum(row)==db**6
        matrix.append(row)
    result=[]
    for init in ('111111','011111'):
        weights=[int(s==init) for s in states]
        seq=[]
        for t in range(8):
            den=db**(6*t)
            assert sum(weights)==den
            vals=[F(sum(w for s,w in zip(states,weights) if s[i]=='1'),den) for i in range(6)]
            vals+=[F(sum(w for s,w in zip(states,weights) if s in selected),den)]
            seq.append(vals)
            weights=[sum(x*y for x,y in zip(weights,col)) for col in zip(*matrix)]
        result.append(seq)
    return result

data=json.loads(Path('six.json').read_text())
with open('membership.csv') as f:
    mem=[r for r in csv.DictReader(f) if r['N']=='6']
with open('figure_data.csv','w',newline='') as f:
    out=csv.writer(f)
    out.writerow(['mode','t','event','p_if_on','p_if_off','absolute_gap_percentage_points'])
    for mode in ['plain','fast']:
        selected={r['state'] for r in mem if r['mode']==mode and r['final_pair']=='1'}
        on,off=exact(mode,selected)
        for t,(a,b) in enumerate(zip(on,off)):
            r=data[mode]['rows'][t]
            for v,k in [(a,'on'),(b,'off')]:
                expected=r[k]+[r['m'+k.title()]]
                assert all(abs(float(x)-y)<1e-12 for x,y in zip(v,expected))
            for j,(x,y) in enumerate(zip(a,b)):
                if j<6 and (j>t or (j-t)%2): assert x==y
                if j<6 and j==t: assert x>y
                out.writerow([mode,t,'M56' if j==6 else 'X'+str(j+1),float(x),float(y),float(100*abs(x-y))])
print('PASS. Integer propagation agrees with the plotted distributions.')
