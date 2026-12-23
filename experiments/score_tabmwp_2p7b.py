import sys, json, time, hashlib
from pathlib import Path
import matched_controls as mc

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 24): h.update(b)
    return h.hexdigest()

def main():
    task, name = sys.argv[1].split(":")
    old, out = Path(sys.argv[2]), Path(sys.argv[3])
    done = out / f"{task}_{name}.json"
    assert not done.exists()
    model = {"final": old/"setup3/models/27b/main", "s2": old/"setup3/models/27b/s2"}.get(
        name, old/f"math/job-57952/big_{name}_model/weights")
    t = time.time()
    mc.load_harness(".")
    ev = mc.H.ev
    if task == "tab":
        items = json.loads(Path("tab.json").read_text())
    else:
        assert task == "gsm"
        from datasets import load_dataset
        ds = load_dataset("openai/gsm8k", "main", split="test")
        items = [dict(idx=i, question=x["question"], gold=ev.parse_gold(x["answer"])) for i, x in enumerate(ds)]
    assert len(items) == {"tab": 1000, "gsm": 1319}[task]
    for x in items: x["gold"] = ev.norm_num(x["gold"])
    prompts = [ev.PREFIX + "Question: " + x["question"] + "\nAnswer:" for x in items]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(model), trust_remote_code=True)
    assert max(len(tok.encode(p)) for p in prompts) <= 1728
    digest = sha(model/"model.safetensors")
    recs = mc.eval_greedy(str(model.resolve()), prompts, items)
    assert len(recs) == len(items)
    r = dict(task=task, name=name, model=str(model), weights_sha256=digest, recs=recs,
             correct=sum(x["greedy"]["ok"] for x in recs), seconds=time.time()-t, complete=True)
    with done.open("x") as f: json.dump(r, f)
    print("DONE", task, name, r["correct"], round(r["seconds"]), flush=True)

if __name__ == "__main__": main()
