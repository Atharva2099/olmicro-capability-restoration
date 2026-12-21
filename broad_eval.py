# Does the sparse Stage 2 graft cost anything beyond GSM8K and passkey?
#   MMLU (5-shot, letter answer), ARC-Challenge + HellaSwag (cloze, per-char normalized log-likelihood),
#   and two RULER-style long-context tasks written here (multi-key passkey, variable tracking) at 32k / 62k.
# Conditions: Stage 2, main, graft_20pct (seed 1 and seed 2 masks), random_20pct (8,192 random neurons).
import argparse, gc, json, os, random, re, string, time
from pathlib import Path

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")

import torch
from datasets import load_dataset
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from tradeoff_main import MODEL, REV_MAIN, REV_S2, build_niah_tasks, write_dir
from sparse_mlp_switches import INTER_SIZE, TARGET_LAYERS, apply_mask_to_sd

LONG = [32000, 62000]
LETTERS = ["A", "B", "C", "D"]


def mmlu_items(n, seed=0):
    test, dev = load_dataset("cais/mmlu", "all", split="test"), load_dataset("cais/mmlu", "all", split="dev")
    shots = {}
    for r in dev:
        shots.setdefault(r["subject"], []).append(r)
    fmt = lambda r: f"Question: {r['question'].strip()}\n" + "".join(f"{L}. {c}\n" for L, c in zip(LETTERS, r["choices"])) + "Answer:"
    idx = random.Random(seed).sample(range(len(test)), n)
    items = []
    for i in idx:
        r = test[i]
        head = f"The following are multiple choice questions (with answers) about {r['subject'].replace('_', ' ')}.\n\n"
        prompt = head + "".join(fmt(s) + f" {LETTERS[s['answer']]}\n\n" for s in shots[r["subject"]][:5]) + fmt(r)
        items.append({"idx": i, "subject": r["subject"], "gold": r["answer"], "prompt": prompt})
    return items


def cloze_items(n, seed=0):
    arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    hs = load_dataset("Rowan/hellaswag", split="validation")
    out = {"arc_c": [], "hellaswag": []}
    for i, r in enumerate(arc):
        if r["answerKey"] in r["choices"]["label"]:
            out["arc_c"].append({"idx": i, "ctx": f"Question: {r['question'].strip()}\nAnswer:", "conts": [" " + c for c in r["choices"]["text"]], "gold": r["choices"]["label"].index(r["answerKey"])})
    for i in random.Random(seed).sample(range(len(hs)), n):
        r = hs[i]
        clean = lambda s: re.sub(r"\[.*?\]", "", s).replace("  ", " ").strip()
        out["hellaswag"].append({"idx": i, "ctx": clean(r["activity_label"] + ": " + r["ctx"]), "conts": [" " + clean(e) for e in r["endings"]], "gold": int(r["label"])})
    return out


def vt_tasks(tok, haystack, lengths, trials, seed=7):
    # RULER-style variable tracking: X1 = value, X2 = X1, ..., X5 = X4 scattered in filler; recover all 5 names.
    rng = random.Random(seed)
    paras = [(t.strip(), len(tok.encode(t.strip() + "\n\n", add_special_tokens=False))) for t in haystack]
    tasks = []
    for L in lengths:
        for tr in range(trials):
            names = ["".join(rng.choices(string.ascii_uppercase, k=5)) for _ in range(5)]
            val = str(rng.randint(10000, 99999))
            chain = [f"VAR {names[0]} = {val}"] + [f"VAR {names[k]} = VAR {names[k-1]}" for k in range(1, 5)]
            q = f"Question: Find all variables that are assigned the value {val} in the text above.\nAnswer: According to the chain of variable assignments in the text above, 5 variables are assigned the value {val}, they are:"
            budget = L - len(tok.encode("\n\n".join(chain + [q]), add_special_tokens=False))
            chunks, cur = [], 0
            while cur < budget:
                txt, ln = rng.choice(paras)
                if cur + ln > budget and chunks:
                    break
                chunks.append(txt); cur += ln
            pos = sorted(rng.sample(range(len(chunks) + 1), 5))
            for k in reversed(range(5)):  # insert in order so the chain reads top to bottom
                chunks.insert(pos[k], chain[k])
            tasks.append({"length": L, "trial": tr, "names": names, "value": val, "prompt": "\n\n".join(chunks) + "\n\n" + q})
    return tasks


def evaluate(model_dir, tok, mmlu, cloze, niah, vt):
    llm = LLM(model=model_dir, tokenizer=model_dir, trust_remote_code=True, dtype="bfloat16", mamba_ssm_cache_dtype="float32",
              max_model_len=65536, enable_prefix_caching=False, gpu_memory_utilization=0.9)
    res, bos = {}, ([tok.bos_token_id] if tok.bos_token_id is not None else [])
    # MMLU: greedy next token restricted to the 4 letter tokens = argmax over " A".." D".
    letter_ids = [tok.encode(" " + L, add_special_tokens=False)[0] for L in LETTERS]
    outs = llm.generate([m["prompt"] for m in mmlu], SamplingParams(max_tokens=1, temperature=0.0, allowed_token_ids=letter_ids), use_tqdm=False)
    res["mmlu"] = [{"idx": m["idx"], "subject": m["subject"], "pred": letter_ids.index(o.outputs[0].token_ids[0]), "ok": letter_ids.index(o.outputs[0].token_ids[0]) == m["gold"]} for m, o in zip(mmlu, outs)]
    # Cloze: sum of log-probs of continuation tokens (prompt_logprobs), divided by continuation characters.
    for task, items in cloze.items():
        seqs, spans = [], []
        for it in items:
            c = bos + tok.encode(it["ctx"], add_special_tokens=False)
            for cont in it["conts"]:
                x = tok.encode(cont, add_special_tokens=False)
                seqs.append(TokensPrompt(prompt_token_ids=c + x)); spans.append((len(c), len(c) + len(x)))
        outs = llm.generate(seqs, SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0), use_tqdm=False)
        lls = [sum(o.prompt_logprobs[p][o.prompt_token_ids[p]].logprob for p in range(a, b)) for o, (a, b) in zip(outs, spans)]
        recs, k = [], 0
        for it in items:
            sc = [lls[k + j] / len(cont) for j, cont in enumerate(it["conts"])]
            k += len(it["conts"])
            pred = max(range(len(sc)), key=sc.__getitem__)
            recs.append({"idx": it["idx"], "pred": pred, "ok": pred == it["gold"]})
        res[task] = recs
    # Long context: multi-key passkey and variable tracking.
    outs = llm.generate([t["prompt"] for t in niah], SamplingParams(temperature=0.0, max_tokens=16, stop=["\n", "."]), use_tqdm=False)
    res["niah"] = []
    for t, o in zip(niah, outs):
        m = re.search(r"\b(\d{6})\b", o.outputs[0].text)
        res["niah"].append({"length": t["length"], "depth": t["depth"], "trial": t["trial"], "ok": bool(m) and m.group(1) == t["code"], "prompt_toks": len(o.prompt_token_ids), "gen": o.outputs[0].text.strip()})
    outs = llm.generate([t["prompt"] for t in vt], SamplingParams(temperature=0.0, max_tokens=64, stop=["\n"]), use_tqdm=False)
    res["vt"] = []
    for t, o in zip(vt, outs):
        got = sum(n in o.outputs[0].text for n in t["names"])
        res["vt"].append({"length": t["length"], "trial": t["trial"], "frac": got / 5, "all": got == 5, "prompt_toks": len(o.prompt_token_ids), "gen": o.outputs[0].text.strip()})
    del llm; gc.collect(); torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n_mmlu", type=int, default=3000)
    ap.add_argument("--n_hs", type=int, default=3000)
    ap.add_argument("--trials", type=int, default=5, help="NIAH trials per depth (x5 depths); VT trials = 5x this")
    ap.add_argument("--conds", nargs="+", default=["s2_base", "main_base", "graft_20pct", "graft_20pct_seed2", "random_20pct"])
    ap.add_argument("--masks1", default="outputs/olmicro14b_sparse_mlp_masks.json")
    ap.add_argument("--masks2", default="outputs/olmicro14b_sparse_mlp_masks_seed2.json")
    ap.add_argument("--out", default="outputs/olmicro14b_broad_eval.json")
    ap.add_argument("--cache", default="/tmp/tradeoff_cache")
    a = ap.parse_args()
    cache = Path(a.cache); d2, dm = cache / "s2", cache / "main"
    snapshot_download(MODEL, revision=REV_S2, local_dir=str(d2))
    snapshot_download(MODEL, revision=REV_MAIN, local_dir=str(dm))
    tok = AutoTokenizer.from_pretrained(str(dm), trust_remote_code=True)
    assert all(len(tok.encode(" " + L, add_special_tokens=False)) == 1 for L in LETTERS)

    m1, m2 = json.loads(Path(a.masks1).read_text()), json.loads(Path(a.masks2).read_text())
    assert all(sum(map(len, m["graft_20pct"].values())) == 8192 for m in (m1, m2))
    rnd = random.Random(123).sample(range(len(TARGET_LAYERS) * INTER_SIZE), 8192)
    masks = {"graft_20pct": m1["graft_20pct"], "graft_20pct_seed2": m2["graft_20pct"],
             "random_20pct": {str(li): sorted(f % INTER_SIZE for f in rnd if f // INTER_SIZE == j) for j, li in enumerate(TARGET_LAYERS)}}

    n_mmlu, n_hs, trials = (20, 20, 1) if a.smoke else (a.n_mmlu, a.n_hs, a.trials)
    mmlu, cloze = mmlu_items(n_mmlu), cloze_items(n_hs)
    if a.smoke:
        cloze["arc_c"] = cloze["arc_c"][:20]
    hay = [r["question"] for r in load_dataset("openai/gsm8k", "main", split="train").select(range(1500))]
    lengths = [4000, 62000] if a.smoke else LONG
    niah = build_niah_tasks(tok, hay, lengths, [0.5] if a.smoke else [0.1, 0.3, 0.5, 0.7, 0.9], trials)
    vt = vt_tasks(tok, hay, lengths, 1 if a.smoke else 5 * trials)

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(out.read_text()) if out.exists() and not a.smoke else {"model": MODEL, "rev_s2": REV_S2, "rev_main": REV_MAIN, "n_mmlu": n_mmlu, "n_hs": n_hs, "trials": trials, "lengths": lengths, "results": {}}
    assert (data["n_mmlu"], data["n_hs"], data["trials"], data["lengths"]) == (n_mmlu, n_hs, trials, lengths), "settings differ from existing output"
    work = dm.parent / "work_broad"
    for name in (["main_base", "graft_20pct"] if a.smoke else a.conds):
        if name in data["results"]:
            continue
        t0 = time.time()
        if name in ("s2_base", "main_base"):
            mdir = str(d2 if name == "s2_base" else dm)
        else:
            sd2, sdm = load_file(str(d2 / "model.safetensors")), load_file(str(dm / "model.safetensors"))
            merged = apply_mask_to_sd(name, masks[name], sd2, sdm)
            del sd2, sdm; gc.collect()
            write_dir(dm, work, merged); del merged; gc.collect()
            mdir = str(work)
        r = evaluate(mdir, tok, mmlu, cloze, niah, vt)
        acc = lambda k: 100 * sum(x["ok"] for x in r[k]) / max(1, len(r[k]))
        nl = {L: f"{sum(x['ok'] for x in r['niah'] if x['length'] == L)}/{sum(1 for x in r['niah'] if x['length'] == L)}" for L in lengths}
        vl = {L: round(100 * sum(x["frac"] for x in r["vt"] if x["length"] == L) / max(1, sum(1 for x in r["vt"] if x["length"] == L)), 1) for L in lengths}
        print(f"[{name:18s}] mmlu={acc('mmlu'):.1f} arc_c={acc('arc_c'):.1f} hs={acc('hellaswag'):.1f} niah={nl} vt%={vl} toks={max(x['prompt_toks'] for x in r['vt'])} in {time.time()-t0:.0f}s", flush=True)
        if a.smoke:
            print("SMOKE sample gens:", r["niah"][-1]["gen"], "|", r["vt"][-1]["gen"], flush=True)
        else:
            data["results"][name] = r
            out.write_text(json.dumps(data))


if __name__ == "__main__":
    main()