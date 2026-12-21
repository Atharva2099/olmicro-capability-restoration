# Fast vLLM evaluation across Olmicro-1.4B checkpoints with async HF prefetch, prefix caching, and paired stats.
# Follows Ai2 Olmicro settings: dtype="bfloat16", mamba_ssm_cache_dtype="float32", VLLM_USE_FLASHINFER_SAMPLER=0.
import argparse, gc, json, math, os, re, shutil, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

import numpy as np
from datasets import load_dataset
from huggingface_hub import snapshot_download
from vllm import LLM, SamplingParams

MODEL = "allenai/olmicro-1.4b-base"
PART_A_REVS = ["stage1-step0308433", "stage2-step0011921", "main"]
PART_B_REVS = [
    "stage1-step0010000", "stage1-step0050000", "stage1-step0150000", "stage1-step0308433",
    *[f"stage2-step{s:07d}" for s in range(1000, 12000, 1000)], "stage2-step0011921",
    *[f"stage3-step{s:07d}" for s in (5000, 10000, 15000, 20000)], "main",
]
SHOTS = [
    ("There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?", "There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been 21 - 15 = 6. The answer is 6."),
    ("If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?", "There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. The answer is 5."),
    ("Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?", "Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they had 74 - 35 = 39. The answer is 39."),
    ("Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?", "Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he gave Denny 20 - 12 = 8. The answer is 8."),
    ("Shawn has five toys. For Christmas, he got two toys each from his mom and dad. How many toys does he have now?", "Shawn started with 5 toys. If he got 2 toys each from his mom and dad, then that is 4 more toys. 5 + 4 = 9. The answer is 9."),
    ("There were nine computers in the server room. Five more computers were installed each day, from monday to thursday. How many computers are now in the server room?", "There were originally 9 computers. For each of 4 days, 5 more computers were added. So 5 * 4 = 20 computers were added. 9 + 20 is 29. The answer is 29."),
    ("Michael had 58 golf balls. On tuesday, he lost 23 golf balls. On wednesday, he lost 2 more. How many golf balls did he have at the end of wednesday?", "Michael started with 58 golf balls. After losing 23 on tuesday, he had 58 - 23 = 35. After losing 2 more, he had 35 - 2 = 33 golf balls. The answer is 33."),
    ("Olivia has $23. She bought five bagels for $3 each. How much money does she have left?", "Olivia had 23 dollars. 5 bagels for 3 dollars each will be 5 x 3 = 15 dollars. So she has 23 - 15 = 8 dollars left. The answer is 8."),
]
PREFIX = "".join(f"Question: {q}\nAnswer: {a}\n\n" for q, a in SHOTS)
STOPS = ["Question:", "Problem:", "<|endoftext|>"]

def norm_num(s):
    s = s.replace(",", "").strip().rstrip(".")
    try:
        v = float(s)
        return str(int(v)) if v.is_integer() else f"{v:g}"
    except Exception:
        return s

def parse_gold(ans):
    return norm_num(re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", ans).group(1))

def parse_pred(txt):
    txt = re.split(r"Question:|Problem:", txt)[0]
    m = re.findall(r"The answer is\s*\$?(-?[\d,]+(?:\.\d+)?)", txt)
    if m:
        return norm_num(m[-1]), "phrase"
    m2 = re.findall(r"-?\d[\d,]*(?:\.\d+)?", txt)
    return (norm_num(m2[-1]), "last_num") if m2 else (None, "none")

def eval_rev(rev_dir, prompts, items, n_samp, top_p_ctrl, prefix_cache=True):
    llm = LLM(
        model=rev_dir, tokenizer=rev_dir, trust_remote_code=True,
        dtype="bfloat16", mamba_ssm_cache_dtype="float32",
        max_model_len=2048, enable_prefix_caching=prefix_cache, gpu_memory_utilization=0.9,
    )
    g_out = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=320, stop=STOPS), use_tqdm=False)
    s_out = llm.generate(prompts, SamplingParams(n=n_samp, temperature=0.7, top_p=0.95, seed=1, max_tokens=320, stop=STOPS), use_tqdm=False)
    c_out = llm.generate(prompts, SamplingParams(temperature=0.7, top_p=1.0, seed=1, max_tokens=320, stop=STOPS), use_tqdm=False) if top_p_ctrl else None

    recs = []
    for i, it in enumerate(items):
        gp, grule = parse_pred(g_out[i].outputs[0].text)
        row = {
            "idx": it["idx"], "gold": it["gold"],
            "greedy": {"pred": gp, "ok": gp == it["gold"], "rule": grule, "finish": g_out[i].outputs[0].finish_reason, "toks": len(g_out[i].outputs[0].token_ids), "gen": g_out[i].outputs[0].text},
            "sampled": [],
        }
        for k, o in enumerate(s_out[i].outputs):
            sp, srule = parse_pred(o.text)
            row["sampled"].append({"seed": k + 1, "pred": sp, "ok": sp == it["gold"], "rule": srule, "finish": o.finish_reason, "toks": len(o.token_ids), "gen": o.text})
        row["sampled_correct"] = sum(x["ok"] for x in row["sampled"])
        if c_out is not None:
            cp, crule = parse_pred(c_out[i].outputs[0].text)
            row["top_p1"] = {"pred": cp, "ok": cp == it["gold"], "rule": crule, "gen": c_out[i].outputs[0].text}
        recs.append(row)
    del llm
    gc.collect()
    import torch; torch.cuda.empty_cache()
    return recs

def paired_stats(a_vals, b_vals, binary=True):
    a, b = np.array(a_vals, float), np.array(b_vals, float)
    rng = np.random.default_rng(42)
    diffs = np.array([b[idx].mean() - a[idx].mean() for idx in (rng.integers(0, len(a), len(a)) for _ in range(2000))])
    out = {"diff": round(float(b.mean() - a.mean()), 4),
           "ci95": [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)],
           "improved": int((b > a).sum()), "worsened": int((b < a).sum())}
    if binary:
        n = out["improved"] + out["worsened"]
        p = float(sum(math.comb(n, k) for k in range(min(out["improved"], out["worsened"]) + 1)) * 2 / (2 ** n)) if n else 1.0
        out["mcnemar_p"] = round(min(1.0, p), 5)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--revs", nargs="+", default=None)
    ap.add_argument("--part", choices=["A", "B", "both"], default="both")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n_samp", type=int, default=3)
    ap.add_argument("--out", default="outputs/olmicro14b_gsm8k_vllm.json")
    ap.add_argument("--cache", default="/tmp/olmicro_cache")
    a = ap.parse_args()

    ds = load_dataset("openai/gsm8k", "main", split="test")
    items_full = [{"idx": i, "question": r["question"], "gold": parse_gold(r["answer"])} for i, r in enumerate(ds)]
    prompts_full = [PREFIX + f"Question: {it['question']}\nAnswer:" for it in items_full]

    if a.smoke:
        d = str(Path(a.cache) / "main")
        snapshot_download(a.model, revision="main", local_dir=d)
        recs = eval_rev(d, prompts_full[:10], items_full[:10], a.n_samp, True)
        print("SMOKE greedy:", sum(r["greedy"]["ok"] for r in recs), "/10  sampled:", sum(r["sampled_correct"] for r in recs), "/", 10 * a.n_samp)
        return

    revs = a.revs if a.revs else sorted(
        set((PART_A_REVS if a.part in ("A", "both") else []) + (PART_B_REVS if a.part in ("B", "both") else [])),
        key=lambda r: PART_B_REVS.index(r) if r in PART_B_REVS else 999)
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(out_path.read_text()) if out_path.exists() else {"model": a.model, "results": {}}
    todo = [r for r in revs if r not in data["results"]]

    cache_root = Path(a.cache)
    def dl(rev):
        d = cache_root / rev
        snapshot_download(a.model, revision=rev, local_dir=str(d))
        return str(d)

    with ThreadPoolExecutor(max_workers=1) as ex:
        fut = ex.submit(dl, todo[0]) if todo else None
        for idx_r, rev in enumerate(todo):
            rev_dir = fut.result()
            fut = ex.submit(dl, todo[idx_r + 1]) if idx_r + 1 < len(todo) else None
            t0 = time.time()
            n_eval = len(items_full) if (a.revs or (a.part in ("A", "both") and rev in PART_A_REVS)) else 200
            recs = eval_rev(rev_dir, prompts_full[:n_eval], items_full[:n_eval], a.n_samp, bool(a.revs) or rev in ("stage2-step0011921", "main"))
            data["results"][rev] = recs
            out_path.write_text(json.dumps(data))
            shutil.rmtree(rev_dir, ignore_errors=True)
            g = sum(r["greedy"]["ok"] for r in recs)
            s = sum(r["sampled_correct"] for r in recs)
            print(f"[{rev:20s}] n={n_eval:4d} greedy={g}/{n_eval} ({100*g/n_eval:4.1f}%) sampled={s}/{n_eval*a.n_samp} ({100*s/(n_eval*a.n_samp):4.1f}%) in {time.time()-t0:.1f}s", flush=True)

    if "stage2-step0011921" in data["results"] and "main" in data["results"]:
        r2, r3 = data["results"]["stage2-step0011921"], data["results"]["main"]
        n = min(len(r2), len(r3))
        print("Paired s2-end -> main (n=%d): greedy=%s" % (n, paired_stats([x["greedy"]["ok"] for x in r2[:n]], [x["greedy"]["ok"] for x in r3[:n]], binary=True)))
        print("Paired s2-end -> main sampled_mean: %s" % paired_stats([x["sampled_correct"]/a.n_samp for x in r2[:n]], [x["sampled_correct"]/a.n_samp for x in r3[:n]], binary=False))

if __name__ == "__main__":
    main()
