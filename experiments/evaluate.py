# Usage: ev.py gsm|tab|long NAME MODEL OUT
import sys, json, time, hashlib
from pathlib import Path
import matched_controls as mc

def main():
    task, name = sys.argv[1:3]
    model, out = Path(sys.argv[3]), Path(sys.argv[4])
    done = out/f"{task}_{name}.json"
    assert not done.exists()
    t = time.time(); mc.load_harness("."); ev = mc.H.ev
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(model), trust_remote_code=True)
    h = hashlib.sha256()
    with open(model/"model.safetensors", "rb") as f:
        while b := f.read(1 << 24): h.update(b)
    r = dict(task=task, name=name, model=str(model), weights_sha256=h.hexdigest())
    if task == "long":
        import transfer_long as L
        from argparse import Namespace
        blocks = L.build_blocks(tok, Namespace(smoke=False, niah_per_depth=20, vt_n=100))
        want = json.loads(Path("hashes.json").read_text())
        assert all(L.block_sha(v[0]) == want[k]["sha"] for k, v in blocks.items()), "prompts differ from 1.4B"
        path = lambda k: out/f"long_{name}_{k.replace('/', '_')}.json"
        def store(k, recs):
            with path(k).open("x") as f: json.dump(recs, f)
        L.run_condition(name, str(model.resolve()), blocks, list(blocks), store, False)
        r["scores"] = {k: sum(x["frac" if k[0] == "v" else "ok"] for x in json.loads(path(k).read_text())) for k in blocks}
    else:
        if task == "tab": items = json.loads(Path("tab.json").read_text())
        else:
            from datasets import load_dataset
            ds = load_dataset("openai/gsm8k", "main", split="test")
            items = [dict(idx=i, question=x["question"], gold=ev.parse_gold(x["answer"])) for i, x in enumerate(ds)]
        assert len(items) == {"tab": 1000, "gsm": 1319}[task]
        for x in items: x["gold"] = ev.norm_num(x["gold"])
        prompts = [ev.PREFIX + "Question: " + x["question"] + "\nAnswer:" for x in items]
        assert max(len(tok.encode(p)) for p in prompts) <= 1728
        recs = mc.eval_greedy(str(model.resolve()), prompts, items)
        assert len(recs) == len(items)
        r.update(recs=recs, correct=sum(x["greedy"]["ok"] for x in recs))
    r.update(seconds=time.time()-t, complete=True)
    with done.open("x") as f: json.dump(r, f)
    print("DONE", task, name, r.get("correct", r.get("scores")), round(r["seconds"]), flush=True)

if __name__ == "__main__": main()
