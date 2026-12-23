from pathlib import Path
import json,sys,time,tempfile
import matched_controls as mc
def complete(p,n):
    if not p.exists():return False
    d=json.loads(p.read_text())
    assert [x['idx'] for x in d['recs']]==list(range(n))
    assert d['greedy_correct']==sum(x['greedy']['ok'] for x in d['recs'])
    return True
if __name__=='__main__':
    name=sys.argv[1]
    if name=='test':
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'trial.json'
            p.with_suffix('.json.tmp').write_text('{')
            assert not complete(p,1)
            mc.atomic_write(p,json.dumps(dict(greedy_correct=1,recs=[dict(idx=0,greedy=dict(ok=True))])))
            assert complete(p,1)
            print('recovery passed')
        sys.exit()
    smoke=name.startswith('smoke')
    n=10 if smoke else 1319
    dest=Path('results')/(name+'.json')
    if complete(dest,n):print('resume skip',name);sys.exit()
    import torch
    from safetensors.torch import load_file
    from datasets import load_dataset
    mc.load_harness('.')
    H=mc.H
    cache=Path(sys.argv[2]); e,f=cache/'s2',cache/'main'
    t=time.time()
    if name.startswith('matched'):cfg=json.loads(Path(name+'.json').read_text())
    elif name=='base':cfg={}
    elif (Path('search')/(name+'.json')).exists():
        cfg=json.loads((Path('search')/(name+'.json')).read_text())
        print('reuse search',name,flush=True)
    else:
        mode,seed,offset,lr,guard=name.removeprefix('smoke_').split('_')
        cfg=dict(target='gold' if mode=='gold' else 's2',seed=int(seed),math_offset=int(offset),lr=float(lr),guard=float(guard),blend=mode=='mix')
        cfg.update(H.sm.run_search(e,f,None,6 if smoke else 30,3,2 if smoke else 40,**cfg))
        mc.atomic_write(Path('search')/(name+'.json'),json.dumps(cfg))
        import os
        os.execv(sys.executable,[sys.executable,*sys.argv])
    ds=load_dataset('openai/gsm8k','main',split='test')
    items=[dict(idx=i,gold=H.ev.parse_gold(ds[i]['answer'])) for i in range(n)]
    prompts=[H.ev.PREFIX+f"Question: {ds[i]['question']}\nAnswer:" for i in range(n)]
    with tempfile.TemporaryDirectory(dir='.') as tmp:
        model=f
        if cfg:
            E,F=[load_file(str(d/'model.safetensors')) for d in (e,f)]
            if 'alpha' in cfg:
                sd=F.copy()
                for i,m in enumerate(cfg['alpha']):
                    for w in ['gate','up','down']:
                        k=f'model.layers.{i}.mlp.{w}_proj.weight'
                        sd[k]=torch.lerp(F[k],E[k],torch.tensor(m,dtype=F[k].dtype))
            else:
                assert sum(map(len,cfg['graft_20pct'].values()))==8192
                sd=H.sm.apply_mask_to_sd('graft',cfg['graft_20pct'],E,F)
            model=Path(tmp)/'weights'
            H.tm.write_dir(f,model,sd)
            del sd,E,F
        recs=mc.eval_greedy(str(model.resolve()),prompts,items)
        g=sum(x['greedy']['ok'] for x in recs)
        mc.atomic_write(dest,json.dumps(dict(cond=name,config=cfg,greedy_correct=g,recs=recs,seconds=time.time()-t)))
        assert complete(dest,n)
        print('RESULT',name,n,g,time.time()-t,flush=True)