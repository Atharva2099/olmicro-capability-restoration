# Test math vs. long-context (4k/16k/32k passkey NIAH) trade-off on Olmicro-1.4B `main`.
import argparse, gc, json, os, random, re, shutil, time
from pathlib import Path

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")

from datasets import load_dataset
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from eval_gsm8k_vllm import PREFIX, STOPS, parse_gold, parse_pred

MODEL = "allenai/olmicro-1.4b-base"
REV_S2 = "stage2-step0011921"
REV_MAIN = "main"
LENGTHS = [4000, 16000, 32000]
DEPTHS = [0.1, 0.3, 0.5, 0.7, 0.9]


def layer_idx(k: str):
    m = re.search(r"model\.layers\.(\d+)\.", k)
    return int(m.group(1)) if m else None


def write_dir(template_dir: Path, out_dir: Path, sd):
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    for f in template_dir.iterdir():
        if f.name not in ("model.safetensors", "SHA256SUMS") and f.is_file():
            shutil.copy2(f, out_dir / f.name)
    save_file(sd, str(out_dir / "model.safetensors"), metadata={"format": "pt"})


def build_niah_tasks(tok, haystack_texts, lengths, depths, trials_per_depth, seed=42):
    rng = random.Random(seed)
    paras = [(t.strip(), len(tok.encode(t.strip() + "\n\n", add_special_tokens=False))) for t in haystack_texts]
    tasks = []
    for L in lengths:
        for d in depths:
            for tr in range(trials_per_depth):
                tags = [f"V{x}" for x in rng.sample(range(10, 99), 4)]
                codes = [str(rng.randint(100000, 999999)) for _ in range(4)]
                target_tag, target_code = tags[0], codes[0]
                needle = f"IMPORTANT NOTE: The secret passkey for vault {target_tag} is {target_code}. Remember this exact 6-digit number."
                decoys = [f"IMPORTANT NOTE: The secret passkey for vault {tags[i]} is {codes[i]}. Remember this exact 6-digit number." for i in range(1, 4)]
                q = f"Question: What is the 6-digit secret passkey for vault {target_tag} mentioned in the text above?\nAnswer: The secret passkey for vault {target_tag} is"
                overhead = len(tok.encode("\n\n".join([needle, *decoys, q]), add_special_tokens=False))
                budget = max(256, L - overhead)
                chunks, cur = [], 0
                while cur < budget:
                    txt, ln = rng.choice(paras)
                    if cur + ln > budget and chunks:
                        break
                    chunks.append(txt)
                    cur += ln
                # Insert target needle at exact paragraph fraction `d` and 3 decoys at other spots
                ins = max(0, min(len(chunks), int(round(len(chunks) * d))))
                chunks.insert(ins, needle)
                for dec in decoys:
                    pos = rng.randint(0, len(chunks))
                    chunks.insert(pos, dec)
                prompt = "\n\n".join(chunks) + "\n\n" + q
                tasks.append({"length": L, "depth": d, "trial": tr, "tag": target_tag, "code": target_code, "decoy_codes": codes[1:], "prompt": prompt})
    return tasks


def eval_both(model_dir, gsm_prompts, gsm_items, niah_tasks, n_samp):
    llm = LLM(
        model=model_dir, tokenizer=model_dir, trust_remote_code=True,
        dtype="bfloat16", mamba_ssm_cache_dtype="float32",
        max_model_len=36000, enable_prefix_caching=False, gpu_memory_utilization=0.9,
    )
    g_out = llm.generate(gsm_prompts, SamplingParams(temperature=0.0, max_tokens=320, stop=STOPS), use_tqdm=False)
    s_out = llm.generate(gsm_prompts, SamplingParams(n=n_samp, temperature=0.7, top_p=0.95, seed=1, max_tokens=320, stop=STOPS), use_tqdm=False)
    n_out = llm.generate([t["prompt"] for t in niah_tasks], SamplingParams(temperature=0.0, max_tokens=16, stop=["\n", "."]), use_tqdm=False)

    gsm_recs = []
    for i, it in enumerate(gsm_items):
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
        gsm_recs.append(row)

    niah_recs = []
    for t, o in zip(niah_tasks, n_out):
        txt = o.outputs[0].text.strip()
        m = re.search(r"\b(\d{6})\b", txt)
        pred = m.group(1) if m else None
        niah_recs.append({
            "length": t["length"], "depth": t["depth"], "trial": t["trial"],
            "code": t["code"], "pred": pred, "ok": pred == t["code"],
            "prompt_toks": len(o.prompt_token_ids), "finish": o.outputs[0].finish_reason, "gen": txt,
        })

    del llm
    gc.collect()
    import torch; torch.cuda.empty_cache()
    return gsm_recs, niah_recs


def make_sd(name, sd2, sdm):
    if name == "s2_base":
        return {k: sd2[k] for k in sd2}, "s2"
    if name == "main_base":
        return {k: sdm[k] for k in sdm}, "main"
    ranges = {"main_fix_0_4": set(range(0, 5)), "main_fix_0_9": set(range(0, 10)), "main_fix_10_19": set(range(10, 20))}
    layers = ranges[name]
    return {k: (sd2[k] if layer_idx(k) in layers else sdm[k]) for k in sdm}, "main"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n_gsm", type=int, default=200)
    ap.add_argument("--n_samp", type=int, default=3)
    ap.add_argument("--trials", type=int, default=4)
    ap.add_argument("--out", default="outputs/olmicro14b_tradeoff_main.json")
    ap.add_argument("--cache", default="/tmp/tradeoff_cache")
    a = ap.parse_args()

    cache = Path(a.cache)
    d2, dm = cache / "s2", cache / "main"
    snapshot_download(MODEL, revision=REV_S2, local_dir=str(d2))
    snapshot_download(MODEL, revision=REV_MAIN, local_dir=str(dm))
    tok = AutoTokenizer.from_pretrained(str(dm), trust_remote_code=True)

    ds_test = load_dataset("openai/gsm8k", "main", split="test")
    ds_train = load_dataset("openai/gsm8k", "main", split="train")
    n_gsm = 10 if a.smoke else a.n_gsm
    gsm_items = [{"idx": i, "question": ds_test[i]["question"], "gold": parse_gold(ds_test[i]["answer"])} for i in range(n_gsm)]
    gsm_prompts = [PREFIX + f"Question: {it['question']}\nAnswer:" for it in gsm_items]
    haystack = [ds_train[i]["question"] for i in range(1500)]
    niah_tasks = build_niah_tasks(tok, haystack, LENGTHS, [0.5] if a.smoke else DEPTHS, 1 if a.smoke else a.trials)

    conds = ["s2_base", "main_fix_0_4"] if a.smoke else ["main_base", "main_fix_0_4", "main_fix_0_9", "main_fix_10_19", "s2_base"]
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(out_path.read_text()) if (out_path.exists() and not a.smoke) else {
        "model": MODEL, "rev_s2": REV_S2, "rev_main": REV_MAIN, "n_gsm": n_gsm, "lengths": LENGTHS, "results": {}
    }

    work_dir = cache / "work"
    for name in conds:
        if not a.smoke and name in data["results"]:
            continue
        t0 = time.time()
        sd2 = load_file(str(d2 / "model.safetensors"))
        sdm = load_file(str(dm / "model.safetensors"))
        merged, tpl = make_sd(name, sd2, sdm)
        del sd2, sdm
        gc.collect()
        write_dir(d2 if tpl == "s2" else dm, work_dir, merged)
        del merged
        gc.collect()
        gsm_recs, niah_recs = eval_both(str(work_dir), gsm_prompts, gsm_items, niah_tasks, a.n_samp)
        shutil.rmtree(work_dir, ignore_errors=True)
        g = sum(r["greedy"]["ok"] for r in gsm_recs)
        s = sum(r["sampled_correct"] for r in gsm_recs)
        by_len = {L: f"{sum(r['ok'] for r in niah_recs if r['length']==L)}/{sum(1 for r in niah_recs if r['length']==L)}" for L in LENGTHS}
        print(f"[{name:15s}] gsm_g={g}/{n_gsm} ({100*g/n_gsm:4.1f}%) gsm_s={s}/{n_gsm*a.n_samp} ({100*s/(n_gsm*a.n_samp):4.1f}%) niah={by_len} in {time.time()-t0:.1f}s", flush=True)
        if not a.smoke:
            data["results"][name] = {"gsm": gsm_recs, "niah": niah_recs}
            out_path.write_text(json.dumps(data))


if __name__ == "__main__":
    main()