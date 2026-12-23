# Matched controls for the Olmicro layer 0-3 MLP graft (Stage 2 -> main), built on the existing harness.
# Question: is the learned neuron mask better than neurons picked by other rules, at the same neuron count?
#
# Rankings: each orders all layer 0-3 MLP neurons (4 x inter_size). A condition grafts the top-k neurons
# (gate row, up row, down column) from Stage 2 into main. Prefixes of one ranking are nested.
#   learned: s2_seed1 (seed 42, train[0:30]), s2_seed2 (seed 7, train[30:60]), gold (CE on gold solutions, seed 42)
#   random1..random5: fixed random permutations
#   wdelta: ||W_s2 - W_main|| per neuron (gate row, up row, down column together)
#   act:    |mean|h|_s2 - mean|h|_main| per neuron on the search prompts (h = silu(gate x) * up x)
# Fractions 1/5/10/20/50% (+100% once). All norms/attention/embeddings stay main's (only MLP rows/cols move).
# Baselines: main and Stage 2 end, same greedy eval. Scoring and prompts come from eval_gsm8k_vllm unchanged.
#
#   uv run python matched_controls.py --mode plan                 # no GPU, lists conditions / status / ETA
#   uv run python matched_controls.py --mode rank --smoke         # tiny search + checks (GPU)
#   uv run python matched_controls.py --mode rank                 # compute/save the 5 non-random rankings (resume)
#   uv run python matched_controls.py --mode eval --smoke         # 10 problems, main + one graft, nothing saved
#   uv run python matched_controls.py --mode eval                 # full test (1,319), one json per condition (resume)
#   uv run python matched_controls.py --mode summary
import argparse, gc, json, os, shutil, sys, time
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True  # importing the repo harness must not write __pycache__ into the repo
REPO = str(Path(__file__).parent)
MODELS = {"1.4b": "allenai/olmicro-1.4b-base", "2.7b": "allenai/olmicro-2.7b-base"}
LAYERS = [0, 1, 2, 3]
FRACS = [1, 5, 10, 20, 50]
LEARNED = {"s2_seed1": dict(target="s2", seed=42, math_offset=0), "s2_seed2": dict(target="s2", seed=7, math_offset=30),
           "gold": dict(target="gold", seed=42, math_offset=0)}
RANKINGS = ["s2_seed1", "s2_seed2", "gold", "wdelta", "act"] + [f"random{i}" for i in range(1, 6)]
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


def conditions(rankings, fracs):
    c = ["main", "s2_end", "all@100"]
    for p in [20, 5, 50, 10, 1]:  # most informative first, so a partial run is still useful
        if p in fracs:
            c += [f"{r}@{p}" for r in rankings]
    return c


# ---------------- rankings ----------------
def weight_delta_scores(d2, dm, inter):
    from safetensors.torch import load_file
    sd2, sdm = load_file(str(d2 / "model.safetensors")), load_file(str(dm / "model.safetensors"))
    out = []
    for li in LAYERS:
        p = f"model.layers.{li}.mlp."
        sq = sum((sd2[p + n + ".weight"].float() - sdm[p + n + ".weight"].float()).pow(2).sum(1 if n != "down_proj" else 0) for n in ("gate_proj", "up_proj", "down_proj"))
        out.append(sq.sqrt().numpy())
    return np.concatenate(out)


def act_scores(d2, dm, inter, n_math):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(str(dm), trust_remote_code=True)
    items, _ = H.sm.build_search_data(tok, n_math, 0)

    @torch.no_grad()
    def mean_abs(model_dir):
        m = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
        acc = [torch.zeros(inter, device="cuda") for _ in LAYERS]
        cnt = [0]
        def collect(j):
            def hook(_m, args):
                acc[j].add_(args[0].abs().float().sum((0, 1)))
            return hook
        hs = [m.model.layers[li].mlp.down_proj.register_forward_pre_hook(collect(j)) for j, li in enumerate(LAYERS)]
        for it in items:
            m(input_ids=it["ids"].to("cuda"), use_cache=False)
            cnt[0] += it["ids"].shape[1]
        for h in hs:
            h.remove()
        res = torch.cat([a / cnt[0] for a in acc]).cpu().numpy()
        del m; gc.collect(); torch.cuda.empty_cache()
        return res
    return np.abs(mean_abs(str(d2)) - mean_abs(str(dm)))


def learned_order(d2, dm, inter, key, work, smoke):
    """Run the unchanged repo search and capture the ordering it used for graft_5pct/graft_20pct."""
    import torch
    n = len(LAYERS) * inter
    orig, seen = torch.argsort, []
    def spy(x, *aa, **kw):
        r = orig(x, *aa, **kw)
        if x.numel() == n:
            seen.append(r.cpu().numpy())
        return r
    cfg = LEARNED[key]
    torch.argsort = spy
    try:
        H.sm.run_search(d2, dm, work / f"masks_{key}.json", 6 if smoke else 30, 1 if smoke else 3, 4 if smoke else 40, cfg["target"], cfg["seed"], cfg["math_offset"])
    finally:
        torch.argsort = orig
    order = seen[1]  # call 0 = off-switch scores, call 1 = graft scores (descending)
    m = json.loads((work / f"masks_{key}.json").read_text())
    got = layer_map(order[:k_of(20, n)], inter)
    assert got == m["graft_20pct"], f"captured order does not reproduce graft_20pct for {key}"
    assert layer_map(order[:k_of(5, n)], inter) == m["graft_5pct"], f"order does not reproduce graft_5pct for {key}"
    return order


def do_rank(a, d2, dm, inter, tag):
    path = Path(a.out_dir) / tag / "orders.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    have = dict(np.load(path)) if path.exists() and not a.smoke else {}
    n = len(LAYERS) * inter
    todo = [k for k in ["wdelta", "act", *LEARNED] if k not in have]
    for key in todo:
        t0 = time.time()
        if key == "wdelta":
            have[key] = np.argsort(-weight_delta_scores(d2, dm, inter), kind="stable")
        elif key == "act":
            have[key] = np.argsort(-act_scores(d2, dm, inter, 6 if a.smoke else 30), kind="stable")
        else:
            have[key] = learned_order(d2, dm, inter, key, Path(a.out_dir) / tag, a.smoke)
        assert sorted(have[key].tolist()) == list(range(n))
        print(f"[rank {key}] done in {time.time()-t0:.1f}s", flush=True)
        if not a.smoke:
            tmp = path.with_suffix(".tmp.npz")
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(tmp, **have)
            os.replace(tmp, path)
    # overlap diagnostics between rankings at 20% (what the controls actually differ in)
    ks = k_of(20, n)
    names = list(have)
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            print(f"[overlap@20%] {x} vs {y}: {len(set(have[x][:ks].tolist()) & set(have[y][:ks].tolist()))}/{ks}")
    return have


def get_order(name, orders, n):
    if name.startswith("random"):
        return np.random.default_rng(int(name[6:])).permutation(n)
    return orders[name]


# ---------------- eval ----------------
def eval_greedy(model_dir, prompts, items):
    """Greedy half of eval_gsm8k_vllm.eval_rev: same LLM args, SamplingParams, stops, parser, record fields."""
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
    rankings = a.rankings or RANKINGS
    conds = conditions(rankings, a.fracs)
    if a.smoke:
        conds = ["main", f"{rankings[0]}@5"]
    root = Path(a.out_dir) / tag / "greedy"
    todo = [c for c in conds if a.smoke or not (root / f"{c}.json").exists()]
    print(f"[eval] {len(conds)} conditions, {len(todo)} to do, n={len(items)}", flush=True)
    if not todo:
        return
    sd2, sdm = load_file(str(d2 / "model.safetensors")), load_file(str(dm / "model.safetensors"))
    work = dm.parent / "work_matched"
    for i, c in enumerate(todo):
        t0 = time.time()
        if c == "main":
            model_dir, k, lm, dist = str(dm), 0, {}, 0.0
        elif c == "s2_end":
            model_dir, k, lm, dist = str(d2), None, {}, None
        else:
            name, pct = c.split("@")
            k = k_of(int(pct), n)
            flat = np.arange(n) if name == "all" else get_order(name, orders, n)[:k]
            lm = layer_map(flat, inter)
            merged = H.sm.apply_mask_to_sd("graft", lm, sd2, sdm)
            dist = float(sum((merged[f"model.layers.{li}.mlp.{w}.weight"].float() - sdm[f"model.layers.{li}.mlp.{w}.weight"].float()).pow(2).sum().item()
                             for li in LAYERS for w in ("gate_proj", "up_proj", "down_proj")) ** 0.5)
            write_dir(dm, work, merged)
            del merged; gc.collect()
            model_dir = str(work)
        t1 = time.time()
        recs = eval_fn(model_dir, prompts, items)
        assert len(recs) == len(items)
        shutil.rmtree(work, ignore_errors=True)
        g = sum(r["greedy"]["ok"] for r in recs)
        row = {"cond": c, "n": len(recs), "k_neurons": k, "per_layer": {l: len(v) for l, v in lm.items()}, "delta_l2": dist,
               "greedy_correct": g, "secs_build": round(t1 - t0, 1), "secs_eval": round(time.time() - t1, 1), "date": time.strftime("%Y-%m-%d"), "recs": recs}
        print(f"[{i+1}/{len(todo)} {c:14s}] greedy={g}/{len(recs)} ({100*g/len(recs):.1f}%) build={row['secs_build']}s eval={row['secs_eval']}s delta_l2={dist}", flush=True)
        if not a.smoke:
            atomic_write(root / f"{c}.json", json.dumps(row))
    if a.smoke:
        print("SMOKE done: nothing saved")


# ---------------- plan / summary ----------------
def load_rows(root):
    return {p.stem: json.loads(p.read_text()) for p in sorted(root.glob("*.json"))} if root.exists() else {}


def do_plan(a, tag):
    conds = conditions(a.rankings or RANKINGS, a.fracs)
    rows = load_rows(Path(a.out_dir) / tag / "greedy")
    done = [c for c in conds if c in rows]
    secs = [r["secs_build"] + r["secs_eval"] for r in rows.values()]
    print(f"{tag}: {len(conds)} conditions, {len(done)} done, {len(conds)-len(done)} remaining")
    if secs:
        print(f"mean {np.mean(secs):.0f}s/condition (+~60-120s vLLM load not counted if fast) -> remaining ≈ {(len(conds)-len(done))*np.mean(secs)/3600:.2f} h")
    else:
        print("no timing yet: run --mode eval --smoke, then the first few conditions, then re-run plan for an ETA")
    print(" ".join(conds))


def do_summary(a, tag):
    rows = load_rows(Path(a.out_dir) / tag / "greedy")
    if "main" not in rows:
        sys.exit("need the main baseline first")
    base = [r["greedy"]["ok"] for r in rows["main"]["recs"]]
    def line(c):
        r = rows[c]; ok = [x["greedy"]["ok"] for x in r["recs"]]
        ps = H.ev.paired_stats(base, ok) if c != "main" else None
        d = f"{100*ps['diff']:+.2f}pp CI[{100*ps['ci95'][0]:+.1f},{100*ps['ci95'][1]:+.1f}] imp/wor {ps['improved']}/{ps['worsened']} p={ps['mcnemar_p']}" if ps else ""
        return f"{c:16s} k={r['k_neurons']!s:>6} delta_l2={r['delta_l2'] if r['delta_l2'] is None else round(r['delta_l2'], 2)!s:>7} {sum(ok):4d}/{len(ok)} ({100*np.mean(ok):.2f}%) {d}"
    for c in ["main", "s2_end", "all@100"]:
        if c in rows:
            print(line(c))
    for rk in [r for r in RANKINGS if not r.startswith("random")]:
        for p in FRACS:
            if f"{rk}@{p}" in rows:
                print(line(f"{rk}@{p}"))
    for p in FRACS:  # random five: spread over seeds
        accs = [100 * rows[f"random{i}@{p}"]["greedy_correct"] / rows[f"random{i}@{p}"]["n"] for i in range(1, 6) if f"random{i}@{p}" in rows]
        if accs:
            print(f"random@{p:<3d} seeds={len(accs)} mean={np.mean(accs):.2f}% min={min(accs):.2f}% max={max(accs):.2f}%")
            for i in range(1, 6):
                if f"random{i}@{p}" in rows:
                    print("  " + line(f"random{i}@{p}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["plan", "rank", "eval", "summary"], required=True)
    ap.add_argument("--size", choices=list(MODELS), default="1.4b")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--rankings", nargs="+", choices=RANKINGS, default=None)
    ap.add_argument("--fracs", nargs="+", type=int, choices=FRACS, default=FRACS)
    ap.add_argument("--n_gsm", type=int, default=1319)
    ap.add_argument("--out_dir", default="out")
    ap.add_argument("--cache", default="/tmp/matched_cache")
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
        return do_rank(a, d2, dm, inter, tag)

    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    n = 10 if a.smoke else a.n_gsm
    items = [{"idx": i, "question": ds[i]["question"], "gold": H.ev.parse_gold(ds[i]["answer"])} for i in range(n)]
    prompts = [H.ev.PREFIX + f"Question: {it['question']}\nAnswer:" for it in items]
    opath = Path(a.out_dir) / tag / "orders.npz"
    if a.smoke and not opath.exists():
        orders = {}
        print("[smoke] no orders.npz: using wdelta only"); orders["wdelta"] = np.argsort(-weight_delta_scores(d2, dm, inter), kind="stable")
        a.rankings = ["wdelta"]
    else:
        orders = {}
        assert a.size == '1.4b' and a.fracs == [20]
        for method, suffix in [('s2_seed1',''),('s2_seed2','_seed2'),('gold','_gold')]:
            m = json.loads(Path(f"olmicro14b_sparse_mlp_masks{suffix}.json").read_text())["graft_20pct"]
            idx = [int(l)*inter+i for l, values in m.items() for i in values]
            assert len(idx) == len(set(idx)) == 8192 and min(idx)>=0 and max(idx)<4*inter
            orders[method] = np.array(idx)
        a.rankings = list(orders) + [f"random{i}" for i in range(1,6)]
    return run_eval(a, d2, dm, inter, tag, orders, items, prompts)


if __name__ == "__main__":
    main()
