import json,sys,hashlib,datetime
import numpy as np
from pathlib import Path
from collections import Counter
print(datetime.datetime.now(datetime.timezone.utc))
tab=json.loads(Path('tab.json').read_text())
assert hashlib.sha256(Path('tab.json').read_bytes()).hexdigest()=='80c9c08b53f35794b98b62ed2bcca41cb57e2baf2fc70532e39c27e373936328'
def norm(s):
    v=float(s.replace(',',''))
    return str(int(v)) if v.is_integer() else f'{v:g}'
def contrast(name,d):
    r=np.random.default_rng(2026)
    z=np.concatenate([d[r.integers(len(d),size=(250,len(d)))].mean(1) for _ in range(40)])
    print(name, np.round(100*np.r_[d.mean(),np.percentile(z,[2.5,97.5])],4))
N='final s2 A B R101 R102 R103 R104 C D E mixA mixB noA noB'.split()
X={};S={}
for n in N:
    t=json.loads((Path(sys.argv[1])/f'tab_{n}.json').read_text())
    assert t['complete'] and t['key']==n
    rows=t['recs']
    assert [str(r['idx']) for r in rows]==[str(i['idx']) for i in tab]
    assert [r['gold'] for r in rows]==[norm(i['gold']) for i in tab]
    g=[r['greedy'] for r in rows]
    X[n]=np.array([a['pred']==r['gold'] for a,r in zip(g,rows)],float)
    assert X[n].sum()==t['correct'] and all(a['ok']==v for a,v in zip(g,X[n]))
    S[n]=X[n]*np.array([a['rule']=='phrase' for a in g])
    print(n,t['correct'],int(S[n].sum()),Counter(a['rule'] for a in g))
def mean(names,M=X):return np.mean([M[n] for n in names],axis=0)
R=N[4:8]
for name,a,b in [('primary','AB',R),('AB-final','AB',['final']),('AB-s2','AB',['s2']),('CDE-random','CDE',R),('AB-mix','AB',['mixA','mixB']),('no-AB',['noA','noB'],'AB')]:
    contrast(name,mean(a)-mean(b))
contrast('strict',mean('AB',S)-mean(R,S))
phrase={n:np.array([r['greedy']['rule']=='phrase' for r in json.loads((Path(sys.argv[1])/f'tab_{n}.json').read_text())['recs']]) for n in N}
for label,a,b in [('AB-s2','AB',['s2']),('CDE-s2','CDE',['s2']),('AB-random','AB',R),('CDE-random','CDE',R)]:
    subset=np.logical_and.reduce([phrase[k] for k in list(a)+list(b)])
    d=mean(a)-mean(b)
    contrast(label+' all',d)
    contrast(label+' shared phrase n='+str(sum(subset)),d[subset])
for n in 'ABCDE':
    print(n,'vs s2 edit only / s2 only',int(X[n]@(1-X['s2'])),int(X['s2']@(1-X[n])))
for name,cond in [('both',X['s2']*X['final']),('earlier',X['s2']*(1-X['final'])),('final',(1-X['s2'])*X['final']),('neither',(1-X['s2'])*(1-X['final']))]:
    print(name,int(cond.sum()),mean('AB')@cond,mean(R)@cond)