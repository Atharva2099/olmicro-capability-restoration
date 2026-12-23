# Magnitude control (variant of extra_controls.py; that file is unchanged).
# extra_controls.py "act" ranks neurons by the CHANGE |mean|h|_s2 - mean|h|_main|. This ranks by the plain activation level of
# MAIN: mag = mean|h|_main per neuron (h = silu(gate x) * up x = input of down_proj), averaged over every token of the same
# 30 GSM8K train[0:30] prompt+solution items the learned search uses (build_search_data(tok, 30, 0)), layers 0-3 only.
# Only the main model is run for the ranking. The top-k neurons by mag (default 20% = 8,192 of 4 x inter_size) are grafted
# (gate row, up row, down column) from Stage 2 into main with the same apply_mask_to_sd, same greedy eval, same scoring
# (eval_gsm8k_vllm), same 1,319 GSM8K test items as extra_controls.py. Nothing is resampled.
# Own output dir (default out_magnitude/); extra_controls' out/ is only READ (main baseline for the summary).
#
#   uv run python magnitude_control.py --mode plan
#   uv run python magnitude_control.py --mode rank --smoke    # 6 items, nothing saved (GPU if present, else CPU/fp32)
#   uv run python magnitude_control.py --mode rank            # saves out_magnitude/<size>/orders.npz
#   uv run python magnitude_control.py --mode eval --smoke    # 10 problems, nothing saved (needs vLLM GPU)
#   uv run python magnitude_control.py --mode eval            # full test -> out_magnitude/<size>/greedy/mag@20.json (resume)
#   uv run python magnitude_control.py --mode summary         # paired vs main in --base_dir (default out/<size>/greedy)
import argparse, gc, json, os, shutil, sys, time
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
REPO = str(Path(__file__).parent)
MODELS = {"1.4b": "allenai/olmicro-1.4b-base", "2.7b": "allenai/olmicro-2.7b-base"}
LAYERS = [0, 1, 2, 3]
FRACS = [1, 5, 10, 20, 50]
H = None  # harness modules, filled by load_harness


def load_harness(repo):
    global H
    sys.path.insert(0, repo)
    import eval_gsm8k_vllm as ev, sparse_mlp_switches as sm, tradeoff_main as tm
    H = argparse.Namespace(ev=ev, sm=sm, tm=tm)


def atomic_write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def k_of(pct, n):
    return n if pct == 100 else int(round(pct / 100 * n))


def layer_map(flat, inter):  # same layout as sparse_mlp_switches.to_layer_map
    mp = {str(li): [] for li in LAYERS}
    for fi in flat:
        mp[str(LAYERS[int(fi) // inter])].append(int(fi) % inter)
    return {k: sorted(v) for k, v in mp.items()}


# ---------------- ranking ----------------
def mag_scores(dm, inter, n_math, items=None):
    """mean |h| of MAIN per neuron, token-averaged over the search items; flat index = layer_pos * inter + neuron."""
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if items is None:
        tok = AutoTokenizer.from_pretrained(str(dm), trust_remote_code=True)
        items, _ = H.sm.build_search_data(tok, n_math, 0)  # same items as the learned s2_seed1 search (math_offset 0)
    with torch.no_grad():
        m = AutoModelForCausalLM.from_pretrained(str(dm), trust_remote_code=True, dtype=torch.bfloat16 if dev == "cuda" else torch.float32, attn_implementation="sdpa").to(dev).eval()
        acc, cnt = [torch.zeros(inter, device=dev) for _ in LAYERS], [0]
        def collect(j):
            def hook(_m, args):
                acc[j].add_(args[0].abs().float().sum((0, 1)))
            return hook
        hs = [m.model.layers[li].mlp.down_proj.register_forward_pre_hook(collect(j)) for j, li in enumerate(LAYERS)]
        for it in items:
            m(input_ids=it["ids"].to(dev), use_cache=False)
            cnt[0] += it["ids"].shape[1]
        for h in hs:
            h.remove()
        return torch.cat([x / cnt[0] for x in acc]).cpu().numpy()


def do_rank(a, dm, inter, tag):
    path = Path(a.out_dir) / tag / "orders.npz"
    have = dict(np.load(path)) if path.exists() and not a.smoke else {}
    n = len(LAYERS) * inter
    if "mag" not in have:
        t0 = time.time()
        sc = mag_scores(dm, inter, 6 if a.smoke else 30)
        assert sc.shape == (n,) and np.isfinite(sc).all() and (sc >= 0).all()
        have["mag"] = np.argsort(-sc, kind="stable")
        assert sorted(have["mag"].tolist()) == list(range(n))
        print(f"[rank mag] {time.time()-t0:.1f}s mean|h|_main min/median/max = {sc.min():.4g}/{np.median(sc):.4g}/{sc.max():.4g}; per-layer mean = {[round(float(x), 4) for x in sc.reshape(len(LAYERS), -1).mean(1)]}")
        if not a.smoke:
            tmp = path.with_suffix(".tmp.npz")
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(tmp, **have)
            os.replace(tmp, path)
    ks = k_of(20, n)
    print(f"[mag@20%] top {ks} per layer: {[len(v) for v in layer_map(have['mag'][:ks], inter).values()]}")
    if a.smoke:
        print("SMOKE done: nothing saved")
    return have


# ---------------- eval ----------------
def eval_greedy(model_dir, prompts, items):
    """Greedy half of eval_gsm8k_vllm.eval_rev: same LLM args, SamplingParams, stops, parser, record fields (as extra_controls)."""
    from vllm import LLM, SamplingParams
    ev = H.ev
    llm = LLM(model=model_dir, tokenizer=model_dir, trust_remote_code=True, dtype="bfloat16", mamba_ssm_cache_dtype="float32",
              max_model_len=2048, enable_prefix_caching=False, gpu_memory_utilization=0.9)
    out = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=320, stop=ev.STOPS), use_tqdm=False)
    recs = []
    for it, o in zip(items, out):
        pred, rule = ev.parse_pred(o.outputs[0].text)
        recs.append({"idx": it["idx"], "gold": it["gold"], "greedy": {"pred": pred, "ok": pred == it["gold"], "rule": rule,
                     "finish": o.outputs[0].finish_reason, "toks": len(o.outputs[0].token_ids), "gen": o.outputs[0].text}})
    del llm; gc.collect()
    import torch; torch.cuda.empty_cache()
    return recs


def run_eval(a, d2, dm, inter, tag, orders, items, prompts, eval_fn=None, write_dir=None):
    from safetensors.torch import load_file
    eval_fn, write_dir = eval_fn or eval_greedy, write_dir or H.tm.write_dir
    n = len(LAYERS) * inter
    conds = [f"mag@{p}" for p in a.fracs]
    root = Path(a.out_dir) / tag / "greedy"
    todo = [c for c in conds if a.smoke or not (root / f"{c}.json").exists()]
    print(f"[eval] {len(conds)} conditions, {len(todo)} to do, n={len(items)}", flush=True)
    if not todo:
        return
    sd2, sdm = load_file(str(d2 / "model.safetensors")), load_file(str(dm / "model.safetensors"))
    work = dm.parent / "work_magnitude"
    for i, c in enumerate(todo):
        t0 = time.time()
        pct = int(c.split("@")[1])
        k = k_of(pct, n)
        lm = layer_map(orders["mag"][:k], inter)
        merged = H.sm.apply_mask_to_sd("graft", lm, sd2, sdm)
        dist = float(sum((merged[f"model.layers.{li}.mlp.{w}.weight"].float() - sdm[f"model.layers.{li}.mlp.{w}.weight"].float()).pow(2).sum().item()
                         for li in LAYERS for w in ("gate_proj", "up_proj", "down_proj")) ** 0.5)
        write_dir(dm, work, merged)
        del merged; gc.collect()
        t1 = time.time()
        recs = eval_fn(str(work), prompts, items)
        shutil.rmtree(work, ignore_errors=True)
        g = sum(r["greedy"]["ok"] for r in recs)
        row = {"cond": c, "n": len(recs), "k_neurons": k, "per_layer": {l: len(v) for l, v in lm.items()}, "delta_l2": dist,
               "greedy_correct": g, "secs_build": round(t1 - t0, 1), "secs_eval": round(time.time() - t1, 1), "date": time.strftime("%Y-%m-%d"), "recs": recs}
        print(f"[{i+1}/{len(todo)} {c:10s}] greedy={g}/{len(recs)} ({100*g/len(recs):.1f}%) build={row['secs_build']}s eval={row['secs_eval']}s delta_l2={dist:.2f}", flush=True)
        if not a.smoke:
            atomic_write(root / f"{c}.json", json.dumps(row))
    if a.smoke:
        print("SMOKE done: nothing saved")


# ---------------- plan / summary ----------------
def load_rows(root):
    return {p.stem: json.loads(p.read_text()) for p in sorted(root.glob("*.json"))} if root.exists() else {}


def do_plan(a, tag):
    conds = [f"mag@{p}" for p in a.fracs]
    rows = load_rows(Path(a.out_dir) / tag / "greedy")
    print(f"{tag}: conditions {conds}, done {[c for c in conds if c in rows]}  (out_dir={a.out_dir})")


def do_summary(a, tag):
    rows = load_rows(Path(a.out_dir) / tag / "greedy")
    base_rows = load_rows(Path(a.base_dir or f"out/{tag}/greedy"))
    if "main" not in base_rows:
        sys.exit("need main.json from extra_controls/matched_controls (--base_dir)")
    base = [r["greedy"]["ok"] for r in base_rows["main"]["recs"]]
    print(f"main {sum(base)}/{len(base)} ({100*np.mean(base):.2f}%)  [from {a.base_dir or f'out/{tag}/greedy'}]")
    for c, r in rows.items():
        ok = [x["greedy"]["ok"] for x in r["recs"]]
        ps = H.ev.paired_stats(base, ok)
        print(f"{c:10s} k={r['k_neurons']:>6} delta_l2={r['delta_l2']:.2f} {sum(ok):4d}/{len(ok)} ({100*np.mean(ok):.2f}%) {100*ps['diff']:+.2f}pp "
              f"CI[{100*ps['ci95'][0]:+.1f},{100*ps['ci95'][1]:+.1f}] imp/wor {ps['improved']}/{ps['worsened']} p={ps['mcnemar_p']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["plan", "rank", "eval", "summary"], required=True)
    ap.add_argument("--size", choices=list(MODELS), default="1.4b")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--fracs", nargs="+", type=int, choices=FRACS, default=[20])
    ap.add_argument("--n_gsm", type=int, default=1319)
    ap.add_argument("--out_dir", default="out_magnitude")
    ap.add_argument("--base_dir", default=None, help="dir with main.json for the summary (default out/<size>/greedy, read-only)")
    ap.add_argument("--cache", default="/tmp/matched_cache")  # same cache layout as extra_controls: <cache>/<tag>/{s2,main}
    ap.add_argument("--repo", default=REPO)
    a = ap.parse_args()
    tag = a.size.replace(".", "")
    if a.mode == "plan":
        return do_plan(a, tag)
    load_harness(a.repo)
    if a.mode == "summary":
        return do_summary(a, tag)

    from huggingface_hub import snapshot_download
    model = MODELS[a.size]
    d2, dm = Path(a.cache) / tag / "s2", Path(a.cache) / tag / "main"
    snapshot_download(model, revision=H.tm.REV_S2, local_dir=str(d2))
    snapshot_download(model, revision=H.tm.REV_MAIN, local_dir=str(dm))
    inter = json.loads((dm / "config.json").read_text())["intermediate_size"]
    H.sm.INTER_SIZE, H.sm.MODEL = inter, model  # sparse_mlp_switches hardcodes the 1.4B width
    if a.mode == "rank":
        return do_rank(a, dm, inter, tag)

    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    n = 10 if a.smoke else a.n_gsm
    items = [{"idx": i, "question": ds[i]["question"], "gold": H.ev.parse_gold(ds[i]["answer"])} for i in range(n)]
    prompts = [H.ev.PREFIX + f"Question: {it['question']}\nAnswer:" for it in items]
    opath = Path(a.out_dir) / tag / "orders.npz"
    if a.smoke and not opath.exists():
        print("[smoke] no orders.npz: computing mag on 6 items")
        orders = {"mag": np.argsort(-mag_scores(dm, inter, 6), kind="stable")}
    else:
        orders = dict(np.load(opath))
    return run_eval(a, d2, dm, inter, tag, orders, items, prompts)


if __name__ == "__main__":
    main()
