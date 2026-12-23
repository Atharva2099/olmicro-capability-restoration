import sys,json,os,tempfile,time
from pathlib import Path
import matched_controls as mc
def read(p):return json.loads(Path(p).read_text())
def save(p,v):mc.atomic_write(Path(p),json.dumps(v))
def winner():
    counts={k:read('data/val_'+k+'.json')['correct'] for k in 'lr01 lr05 lr10 lr25 lr1 lr05x lr25x'.split()}
    return max(counts,key=counts.get)
def run():
    task,n=sys.argv[1].split(':')
    small=task.startswith('tiny')
    base=task.removeprefix('tiny')
    root=Path('data')
    done=root/(task+'_'+n+'.json')
    if done.exists():
        assert read(done)['complete']
        print('reused',done);return
    t=time.time()
    mc.load_harness('.')
    h=mc.H
    from datasets import load_dataset
    from safetensors.torch import load_file
    from transformers import AutoTokenizer
    import torch
    cache=Path(sys.argv[2])/('27b' if base=='big' else '14b')
    e,f=cache/'s2',cache/'main'
    m=read('masks.json')
    key=winner() if n=='winner' else n
    maskfile=root/('mask_'+key+'.json')
    if key.startswith('lr') and key not in m:
        if not maskfile.exists():
            r,steps={'lr01':(.01,40),'lr10':(.1,40),'lr05x':(.05,80),'lr25x':(.25,80)}[key]
            cfg=h.sm.run_search(e,f,None,30,3,steps,target='gold',seed=42,math_offset=0,lr=r,guard=.5)
            save(maskfile,cfg)
            os.execv(sys.executable,[sys.executable,*sys.argv])
        m[key]=read(maskfile)['graft_20pct']
    with tempfile.TemporaryDirectory(dir='.') as tmp:
        model=e if key=='s2' else f
        if key in m:
            E,F=[load_file(str(d/'model.safetensors')) for d in (e,f)]
            if key.startswith('mix'):
                sd=F.copy()
                for i,a in enumerate(m[key]):
                    for w in ('gate','up','down'):
                        k=f'model.layers.{i}.mlp.{w}_proj.weight'
                        sd[k]=torch.lerp(F[k],E[k],torch.tensor(a,dtype=F[k].dtype))
            else:sd=h.sm.apply_mask_to_sd('graft',m[key],E,F)
            model=Path(tmp)/'weights'
            h.tm.write_dir(f,model,sd)
            del sd,E,F
        else:assert key in ['s2','final']
        tok=AutoTokenizer.from_pretrained(str(f),trust_remote_code=True)
        report=dict(task=task,name=n,key=key)
        if base in ('long','shortctx','farctx'):
            import transfer_long as L
            from argparse import Namespace
            blocks=L.build_blocks(tok,Namespace(smoke=False,niah_per_depth=20,vt_n=100))
            expected=read('hashes.json')
            assert all(L.block_sha(v[0])==expected[k]['sha'] for k,v in blocks.items())
            use=[k for k in blocks if (key!='s2' or k.endswith('62000')) and (base!='shortctx' or k.endswith('32000')) and (base!='farctx' or k.endswith('62000'))]
            paths={k:root/(task+'_'+n+'_'+k.replace('/','_')+'.json') for k in use}
            if small:blocks={k:(v[0][:2],*v[1:]) for k,v in blocks.items()}
            todo=[k for k in use if not paths[k].exists()]
            if todo:L.run_condition(n,str(model.resolve()),blocks,todo,lambda k,r:save(paths[k],r),False)
            for k in use:L.validate_block(k,read(paths[k]),blocks[k][0],blocks[k][2])
            report.update(blocks=use)
        else:
            if base=='tab':items=read('tab.json')
            else:
                assert base in ('big','val','test')
                ds=load_dataset('openai/gsm8k','main',split='train' if base=='val' else 'test')
                items=[dict(idx=i,question=ds[i]['question'],gold=h.ev.parse_gold(ds[i]['answer'])) for i in (range(2500,2756) if base=='val' else range(1319))]
            if small:items=items[:6]
            for x in items:x['gold']=h.ev.norm_num(x['gold'])
            prompts=[h.ev.PREFIX+"Question: "+x['question']+"\nAnswer:" for x in items]
            assert max(len(tok.encode(p)) for p in prompts)<=1728
            recs=mc.eval_greedy(str(model.resolve()),prompts,items)
            assert len(recs)==len(items)
            report.update(recs=recs,correct=sum(r['greedy']['ok'] for r in recs))
        report.update(seconds=time.time()-t,complete=True)
        save(done,report)
        print('DONE',task,n,key,report.get('correct'),report['seconds'],flush=True)
if __name__=='__main__':run()