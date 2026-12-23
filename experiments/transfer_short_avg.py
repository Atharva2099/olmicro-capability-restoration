# transfer_short.py + an "average" condition (50:50 weight average of Stage 2 end and main, built by average_checked.py).
# Everything else is identical to transfer_short.py (tasks, seeds, conditions, masks, scorers, metrics, summary); changes are marked "AVG".
# The average weights must already exist in <cache>/average (next to <cache>/main and <cache>/s2).
# Same --out default and settings as transfer_short.py, so a run extends the existing output file (paired vs main_base); no item is resampled.
# Usage:  uv run python transfer_short_avg.py --conds average            # only the average condition, resumes into --out
#         uv run python transfer_short_avg.py --smoke --conds average    # tiny run, nothing saved
#
# Does the sparse Stage 2 -> main graft transfer / cost anything on SVAMP, generated arithmetic, passkey, variable tracking?
# Conditions (all greedy, same items for every condition so results are paired):
#   s2_base, main_base, graft_20pct (learned mask, seed 1), graft_20pct_seed2 (learned mask, seed 2),
#   random_20pct (8,192 random neurons, same draw as broad_eval.py), mlp_only_100pct (every layer 0-3 MLP neuron from Stage 2),
#   average (AVG: 0.5*Stage 2 end + 0.5*main, all weights).
# Tasks (this short version builds only the first two; build_blocks returns before the long tasks, as in transfer_short.py):
#   svamp   : all 1000 SVAMP problems (train+test), GSM8K 8-shot PREFIX, strict "The answer is N" scoring.
#   arith   : deterministic generated integer arithmetic (5 types x n), same PREFIX, same strict scoring.
# Resume: results are written after every (condition, block); rerun the same command to continue.
# Needs the repo's src/pythia-neuron-growth on sys.path: run from that dir, copy this file there, or set OLMICRO_SRC.
import argparse, gc, json, math, os, random, re, sys, time
from pathlib import Path

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
if os.environ.get("OLMICRO_SRC"):
    sys.path.insert(0, os.environ["OLMICRO_SRC"])

import torch
from datasets import concatenate_datasets, load_dataset
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from broad_eval import vt_tasks
from eval_gsm8k_vllm import PREFIX, STOPS, norm_num
from sparse_mlp_switches import INTER_SIZE, TARGET_LAYERS, apply_mask_to_sd
from tradeoff_main import DEPTHS, MODEL, REV_MAIN, REV_S2, build_niah_tasks, write_dir

LONG = [32000, 62000]
CONDS = ["s2_base", "main_base", "graft_20pct", "graft_20pct_seed2", "random_20pct", "mlp_only_100pct", "average"]  # AVG: + average
SMOKE_CONDS = ["main_base", "graft_20pct", "mlp_only_100pct"]
ANS_RE = re.compile(r"The answer is\s*\$?(-?[\d,]+(?:\.\d+)?)")


# ---------- short-context tasks ----------
def svamp_items(n=None):
    ds = load_dataset("ChilleD/SVAMP")
    ds = concatenate_datasets([ds["train"], ds["test"]])  # 700 + 300 = 1000
    items = []
    for i, r in enumerate(ds):
        q = r.get("question_concat") or f"{r['Body'].strip()} {r['Question'].strip()}"
        items.append({"idx": i, "prompt": PREFIX + f"Question: {q.strip()}\nAnswer:", "gold": norm_num(str(r["Answer"]))})
    return items[:n] if n else items


def arith_items(n, seed=2026):
    # Deterministic, integer-valued, non-negative answers. Same text for every condition.
    rng = random.Random(seed)
    kinds = {  # name: (symbol, lo_a, hi_a, lo_b, hi_b, fn)
        "add2": ("+", 10, 99, 10, 99, lambda a, b: a + b),
        "add4": ("+", 1000, 9999, 1000, 9999, lambda a, b: a + b),
        "sub3": ("-", 100, 999, 100, 999, lambda a, b: a - b),
        "mul2": ("*", 10, 99, 10, 99, lambda a, b: a * b),
        "mul3x2": ("*", 100, 999, 10, 99, lambda a, b: a * b),
    }
    items = []
    for kind, (sym, la, ha, lb, hb, fn) in kinds.items():
        seen = set()
        while len(seen) < n:
            a, b = rng.randint(la, ha), rng.randint(lb, hb)
            if sym == "-" and a < b:
                a, b = b, a
            if (a, b) in seen:
                continue
            seen.add((a, b))
            items.append({"idx": len(items), "kind": kind, "prompt": PREFIX + f"Question: What is {a} {sym} {b}?\nAnswer:", "gold": str(fn(a, b))})
    return items


def score_math(it, text):
    # Strict: first "The answer is <number>" in the generation must equal gold (numeric compare after stripping commas/.0).
    # No fallback to "last number in text"; if the phrase is missing the item is wrong (pred=None).
    m = ANS_RE.search(text)
    pred = norm_num(m.group(1)) if m else None
    return {"idx": it["idx"], **({"kind": it["kind"]} if "kind" in it else {}), "gold": it["gold"], "pred": pred, "ok": pred == it["gold"], "gen": text.strip()[:200]}


def score_niah(it, text):
    m = re.search(r"\b(\d{6})\b", text)
    pred = m.group(1) if m else None
    return {"length": it["length"], "depth": it["depth"], "trial": it["trial"], "pred": pred, "ok": pred == it["code"], "decoy": pred in it["decoy_codes"], "gen": text.strip()[:60]}


def score_vt(it, text):
    got = sum(n in text for n in it["names"])
    return {"length": it["length"], "trial": it["trial"], "frac": got / 5, "ok": got == 5, "gen": text.strip()[:100]}


# ---------- novel filler ----------
def novel_haystack(n=3000, seed=0):
    # WikiText-2 paragraphs (40+ words, no long digit runs so they cannot be mistaken for a 6-digit passkey).
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    paras = []
    for t in ds["text"]:
        t = re.sub(r" @(.)@ ", r"\1", t.strip())
        if len(t.split()) >= 40 and not t.startswith("=") and not re.search(r"\d{5,}", t):
            paras.append(t)
    random.Random(seed).shuffle(paras)
    assert len(paras) >= n, len(paras)
    return paras[:n]


def build_blocks(tok, a):
    """Returns {key: (items, SamplingParams, scorer)}; item order is fixed so every condition sees identical prompts."""
    smoke = a.smoke
    lengths = [4000, 62000] if smoke else LONG
    depths = [0.5] if smoke else DEPTHS
    trials = 1 if smoke else a.niah_per_depth
    n_vt = 2 if smoke else a.vt_n
    gsm = SamplingParams(temperature=0.0, max_tokens=320, stop=STOPS)
    blocks = {
        "svamp": (svamp_items(10 if smoke else None), gsm, score_math),
        "arith": (arith_items(2 if smoke else a.arith_n), gsm, score_math),
    }
    return blocks
    gsm_hay = [r["question"] for r in load_dataset("openai/gsm8k", "main", split="train").select(range(1500))]
    fillers = {"existing": (gsm_hay, 42, 7), "novel": (novel_haystack(300 if smoke else 3000), 142, 107)}
    for fname, (hay, s_n, s_v) in fillers.items():
        niah = build_niah_tasks(tok, hay, lengths, depths, trials, seed=s_n)
        vt = vt_tasks(tok, hay, lengths, n_vt, seed=s_v)
        for L in lengths:
            blocks[f"niah/{fname}/{L}"] = ([t for t in niah if t["length"] == L], SamplingParams(temperature=0.0, max_tokens=16, stop=["\n", "."]), score_niah)
            blocks[f"vt/{fname}/{L}"] = ([t for t in vt if t["length"] == L], SamplingParams(temperature=0.0, max_tokens=64, stop=["\n"]), score_vt)
    for L in lengths:  # every long block should have exactly 100 paired items in the full run
        for k in (f"niah/existing/{L}", f"vt/existing/{L}"):
            assert smoke or len(blocks[k][0]) == 100, (k, len(blocks[k][0]))
    return blocks


# ---------- conditions ----------
def make_masks(a):
    m1, m2 = (json.loads(Path(p).read_text()) for p in (a.masks1, a.masks2))
    assert all(sum(map(len, m["graft_20pct"].values())) == 8192 for m in (m1, m2))
    rnd = random.Random(123).sample(range(len(TARGET_LAYERS) * INTER_SIZE), 8192)  # identical to broad_eval.py
    return {"graft_20pct": m1["graft_20pct"], "graft_20pct_seed2": m2["graft_20pct"],
            "random_20pct": {str(li): sorted(f % INTER_SIZE for f in rnd if f // INTER_SIZE == j) for j, li in enumerate(TARGET_LAYERS)},
            "mlp_only_100pct": {str(li): list(range(INTER_SIZE)) for li in TARGET_LAYERS}}


def average_dir(dm):
    """AVG: full-model dir of 0.5*s2 + 0.5*main, next to <cache>/main and <cache>/s2 (built by average_checked.py)."""
    d = Path(dm).parent / "average"
    assert d.is_dir() and any(d.glob("*.safetensors")), f"{d} missing: build it with average_checked.py --s2 <cache>/s2 --main <cache>/main --out {d}"
    return str(d)


def run_condition(name, mdir, blocks, todo, store):
    llm = LLM(model=mdir, tokenizer=mdir, trust_remote_code=True, dtype="bfloat16", mamba_ssm_cache_dtype="float32",
              max_model_len=65536, enable_prefix_caching=False, gpu_memory_utilization=0.9)
    for key in todo:
        items, sp, scorer = blocks[key]
        t0 = time.time()
        outs = llm.generate([it["prompt"] for it in items], sp, use_tqdm=False)
        recs = [{**scorer(it, o.outputs[0].text), "prompt_toks": len(o.prompt_token_ids), "finish": o.outputs[0].finish_reason} for it, o in zip(items, outs)]
        assert len(recs) == len(items)
        for rec, item, out in zip(recs, items, outs):
            rec["target"] = item.get("gold", item.get("names", item.get("code")))
            rec["gen"] = out.outputs[0].text
        store(key, recs)
        print(f"[{name:18s}] {key:22s} acc={100*sum(r['ok'] for r in recs)/len(recs):5.1f}% n={len(recs)} in {time.time()-t0:.0f}s", flush=True)
    del llm; gc.collect(); torch.cuda.empty_cache()


# ---------- summary (paired vs main_base) ----------
def sign_test_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def summarize(results, ref="main_base"):
    keys = sorted({k for r in results.values() for k in r})
    print(f"\nAccuracy % (strict ok); '+x/-y' = items cond got right/wrong that {ref} got wrong/right; p = exact two-sided sign test on those")
    for k in keys:
        print(f"\n== {k}")
        for c in CONDS:
            if k not in results.get(c, {}):
                continue
            r = results[c][k]; acc = 100 * sum(x["ok"] for x in r) / len(r)
            line = f"  {c:18s} {acc:5.1f}%  (n={len(r)})"
            if c != ref and k in results.get(ref, {}):
                rr = results[ref][k]; assert len(rr) == len(r)
                b = sum(x["ok"] and not y["ok"] for x, y in zip(r, rr)); d = sum(y["ok"] and not x["ok"] for x, y in zip(r, rr))
                line += f"  vs {ref}: +{b}/-{d} p={sign_test_p(b, d):.3f}"
            if k.startswith("vt/"):
                line += f"  mean_frac={100*sum(x['frac'] for x in r)/len(r):.1f}%"
            print(line)
        if k == "arith":
            for kind in sorted({x["kind"] for x in results[next(c for c in CONDS if k in results.get(c, {}))][k]}):
                print(f"    {kind:7s} " + " ".join(f"{c}={sum(x['ok'] for x in results[c][k] if x['kind']==kind)}" for c in CONDS if k in results.get(c, {})))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="tiny run on main_base/graft_20pct/mlp_only_100pct (or --conds), nothing saved")
    ap.add_argument("--arith_n", type=int, default=100, help="problems per arithmetic type (5 types)")
    ap.add_argument("--niah_per_depth", type=int, default=20, help="x5 depths = 100 per length")
    ap.add_argument("--vt_n", type=int, default=100, help="variable-tracking items per length")
    ap.add_argument("--conds", nargs="+", default=None, choices=CONDS, help="default: all seven incl. average (smoke: main_base graft_20pct mlp_only_100pct)")
    ap.add_argument("--masks1", default="outputs/olmicro14b_sparse_mlp_masks.json")
    ap.add_argument("--masks2", default="outputs/olmicro14b_sparse_mlp_masks_seed2.json")
    ap.add_argument("--out", default="outputs/olmicro14b_transfer_eval.json")
    ap.add_argument("--cache", default="/tmp/tradeoff_cache", help="holds main/, s2/ and (for average) average/")
    ap.add_argument("--summary_only", action="store_true", help="print paired summary from --out and exit")
    a = ap.parse_args()
    out = Path(a.out)
    if a.summary_only:
        return summarize(json.loads(out.read_text())["results"])

    cache = Path(a.cache); d2, dm = cache / "s2", cache / "main"
    snapshot_download(MODEL, revision=REV_S2, local_dir=str(d2))
    snapshot_download(MODEL, revision=REV_MAIN, local_dir=str(dm))
    tok = AutoTokenizer.from_pretrained(str(dm), trust_remote_code=True)
    blocks = build_blocks(tok, a)
    masks = make_masks(a)
    conds = a.conds or (SMOKE_CONDS if a.smoke else CONDS)
    if "average" in conds:
        average_dir(dm)  # AVG: fail fast, before any GPU work

    settings = {"smoke": a.smoke, "arith_n": a.arith_n, "niah_per_depth": a.niah_per_depth, "vt_n": a.vt_n, "blocks": {k: len(v[0]) for k, v in blocks.items()}}
    out.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(out.read_text()) if out.exists() and not a.smoke else {"model": MODEL, "rev_s2": REV_S2, "rev_main": REV_MAIN, "settings": settings, "results": {}}
    assert data["settings"] == settings, "settings differ from existing output; use a new --out"
    results = data["results"]

    def saver(name):
        def store(key, recs):
            if a.smoke:
                print("  SMOKE sample:", recs[-1]); return
            results.setdefault(name, {})[key] = recs
            temp = out.with_suffix(".tmp")
            temp.write_text(json.dumps(data))
            temp.replace(out)
        return store

    work = dm.parent / "work_transfer"
    for name in conds:
        todo = [k for k in blocks if a.smoke or k not in results.get(name, {})]
        if not todo:
            continue
        if name in ("s2_base", "main_base", "average"):  # AVG: average is a ready-made full model dir
            mdir = str(d2) if name == "s2_base" else str(dm) if name == "main_base" else average_dir(dm)
        else:
            sd2, sdm = load_file(str(d2 / "model.safetensors")), load_file(str(dm / "model.safetensors"))
            merged = apply_mask_to_sd(name, masks[name], sd2, sdm)
            del sd2, sdm; gc.collect()
            write_dir(dm, work, merged); del merged; gc.collect()
            mdir = str(work)
        run_condition(name, mdir, blocks, todo, saver(name))
    if not a.smoke:
        summarize(results)


if __name__ == "__main__":
    main()
