import numpy as np,json
from pathlib import Path
x=np.load('orders.npz')
A,B=[json.loads(Path('olmicro14b_sparse_mlp_masks'+s+'.json').read_text())['graft_20pct'] for s in ('','_seed2')]
def ids(d):return np.array([int(k)*10240+i for k,v in d.items() for i in v])
a,b=ids(A),ids(B)
assert len(np.intersect1d(a,b))==4318
layer=np.arange(40960)//10240
def bins(k):
    assert np.array_equal(np.sort(x[k]),np.arange(40960))
    return np.argsort(x[k])//4096
def hist(i):return np.bincount(g[i],minlength=g.max()+1)
for g in [layer,layer*10+bins('wdelta'),layer*100+10*bins('wdelta')+bins('act')]:
    n=hist(np.arange(40960)); u,v=hist(a),hist(b)
    ok=n>0
    print('nonempty strata',sum(ok),'expected',sum(u[ok]*v[ok]/n[ok]))
    rng=np.random.default_rng(2026)
    null=sum(rng.hypergeometric(i,k-i,j,10000) for i,j,k in zip(u,v,n) if i*j)
    print('null',np.percentile(null,[2.5,97.5]),max(null))
    if g.max()!=39:continue
    for seed in range(101,111):
        r=np.random.default_rng(seed)
        t=u if seed%2 else v
        sel=np.concatenate([r.choice(np.flatnonzero(g==j),size=count,replace=False) for j,count in enumerate(t)])
        assert len(set(sel))==8192 and np.array_equal(hist(sel),t)
        Path('matched'+str(seed)+'.json').write_text(json.dumps({'graft_20pct':{str(i):sorted((sel[sel//10240==i]%10240).tolist()) for i in range(4)}}))