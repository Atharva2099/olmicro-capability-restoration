import hashlib, json, re
from pathlib import Path
from collections import Counter
import numpy as np
root=Path('..')/'tests'
ev=Path(__import__('sys').argv[1])
x=json.load(open('problems_test.json'))
seen=set(); tab=[]
for i in sorted(x,key=lambda i:hashlib.sha256(('olmicro2026:'+i).encode()).digest()):
    r=x[i]
    if r['ques_type']!='free_text' or not re.fullmatch(r'-?\d+(?:\.\d+)?',r['answer'].replace(',','')): continue
    t=r['table'].strip()
    if t in seen or len(t)+len(r['question'])>750:continue
    seen.add(t)
    tab.append(dict(idx=i,question=(r['table_title'] or '')+'\n'+t+'\n'+r['question'],gold=r['answer']))
    if len(tab)==1000:break
assert len(tab)==1000
print(Counter(x[i['idx']]['ans_type'] for i in tab))
Path('tab.json').write_text(json.dumps(tab))
Path('hashes.json').write_text(json.dumps(json.load(open(ev/'controls62.json'))['settings']['blocks']))
m={}
for n,s in [('A',''),('B','_seed2')]:
    m[n]=json.load(open(root/('olmicro14b_sparse_mlp_masks'+s+'.json')))['graft_20pct']
for n,s in zip(['C','D','E','noA','noB','mixA','mixB','lr05','lr1'],['kl_19_60_0.25_0.5','kl_83_90_0.25_0.5','kl_137_120_0.25_0.5','kl_42_0_0.25_0.0','kl_7_30_0.25_0.0','mix_42_0_0.25_0.5','mix_7_30_0.25_0.5','gold_42_0_0.05_0.5','gold_42_0_1.0_0.5']):
    q=json.load(open(root/'search'/(s+'.json')))
    m[n]=q.get('alpha',q.get('graft_20pct'))
m['lr25']=json.load(open(ev/'curves/14b/masks_gold.json'))['graft_20pct']
for s in range(101,105):m['R'+str(s)]=json.load(open(root/f'matched{s}.json'))['graft_20pct']
w=np.load(ev/'curves/27b/orders.npz')['wdelta']
assert np.array_equal(np.sort(w),np.arange(49152))
g=np.arange(len(w))//12288*10+np.argsort(w)*10//len(w)
for seed in range(201,211):
    d=json.load(open(ev/f'curves/27b/masks_s2_seed{1 if seed%2 else 2}.json'))['graft_20pct']
    a=[int(l)*12288+i for l,z in d.items() for i in z]
    counts=np.bincount(g[a],minlength=40)
    rng=np.random.default_rng(seed)
    sel=np.concatenate([rng.choice(np.flatnonzero(g==j),n,replace=False) for j,n in enumerate(counts)])
    assert len(set(sel))==9830 and np.array_equal(np.bincount(g[sel],minlength=40),counts)
    m['big'+str(seed)]={str(i):sorted((sel[sel//12288==i]%12288).tolist()) for i in range(4)}
Path('masks.json').write_text(json.dumps(m))