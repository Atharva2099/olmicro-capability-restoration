# LOW-MEMORY VARIANT of src/pythia-neuron-growth/sparse_mlp_switches.py (identical except marked "LOWMEM").
# Chantless-style sparse binary neuron switch search (--mode search) & held-out vLLM eval (--mode eval)
# on Olmicro-1.4B Layers 0-3 MLPs (40,960 neurons):
#   A. off_5pct:    mute bottom 5% (2,048) neurons in Stage 3 model (zero Stage 2 weights)
#   B. graft_5pct:  graft top 5% (2,048) Stage 2 MLP neurons into Stage 3 model
#   C. graft_20pct: graft top 20% (8,192) Stage 2 MLP neurons into Stage 3 model
#   D. random_5pct: blind control — graft 2,048 random Stage 2 MLP neurons (seed=42)
import argparse, gc, json, os, random, re, shutil, time
from pathlib import Path

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint  # LOWMEM
from datasets import load_dataset
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from eval_gsm8k_vllm import PREFIX, eval_rev, parse_gold
from tradeoff_main import DEPTHS, LENGTHS, MODEL, REV_MAIN, REV_S2, build_niah_tasks, eval_both, write_dir

TARGET_LAYERS = [0, 1, 2, 3]
INTER_SIZE = 10240
CKPT = {"on": False}  # LOWMEM: flipped on only around the long guardrail forward


def enable_layer_checkpointing(model):  # LOWMEM
    """Wrap every decoder layer's forward: when CKPT['on'] and grad is enabled, recompute activations in backward.
    Non-reentrant checkpoint accepts kwargs, keeps RNG state (default) and the module's eval mode; hooks inside the
    layer (down_proj pre-hooks, grafted mlp.forward) just run again during recompute and hold no state."""
    for layer in model.model.layers:
        orig = layer.forward
        def fwd(*args, _orig=orig, **kwargs):
            if CKPT["on"] and torch.is_grad_enabled():
                return checkpoint(_orig, *args, use_reentrant=False, **kwargs)
            return _orig(*args, **kwargs)
        layer.forward = fwd


def guardrail_logits(model, nit):  # LOWMEM
    CKPT["on"] = True
    try:
        return model(input_ids=nit["ids"].to("cuda"), use_cache=False).logits[0, nit["start"]:nit["end"]].float()
    finally:
        CKPT["on"] = False


def format_train_solution(raw_ans: str) -> str:
    # Convert GSM8K train gold answer ("... <<3+4=7>>7\n#### 7") into our 8-shot style ("... The answer is 7.")
    gold = parse_gold(raw_ans)
    body = raw_ans.split("####")[0].strip()
    body = re.sub(r"<<[^>]+>>", "", body)
    body = re.sub(r"\s+", " ", body).strip()
    if body and not body.endswith("."):
        body += "."
    return f" {body} The answer is {gold}."


def build_search_data(tok, n_math: int, n_niah: int, math_offset: int = 0):
    ds_train = load_dataset("openai/gsm8k", "main", split="train")
    math_items = []
    for i in range(math_offset, math_offset + n_math):
        q = ds_train[i]["question"]
        prompt = PREFIX + f"Question: {q}\nAnswer:"
        sol = format_train_solution(ds_train[i]["answer"])
        p_ids = tok.encode(prompt, add_special_tokens=False)
        s_ids = tok.encode(sol, add_special_tokens=False)
        # Predict solution tokens starting from the last prompt token
        full_ids = p_ids + s_ids
        start_pos = len(p_ids) - 1
        end_pos = len(full_ids) - 1  # predicts s_ids[0..len(s_ids)-1]
        math_items.append({"ids": torch.tensor([full_ids], dtype=torch.long), "start": start_pos, "end": end_pos})

    haystack = [ds_train[i]["question"] for i in range(200, 1700)]
    niah_tasks = build_niah_tasks(tok, haystack, [4000], [0.5], n_niah, seed=99)
    niah_items = []
    for t in niah_tasks:
        full_ids = tok.encode(t["prompt"] + " " + t["code"], add_special_tokens=False)
        end_pos = len(full_ids) - 1
        start_pos = max(0, end_pos - 64)
        niah_items.append({"ids": torch.tensor([full_ids], dtype=torch.long), "start": start_pos, "end": end_pos})
    return math_items, niah_items


@torch.no_grad()
def cache_teacher_probs(model_dir: str, items):
    model = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    probs_list = []
    for it in items:
        logits = model(input_ids=it["ids"].to("cuda"), use_cache=False).logits[0, it["start"]:it["end"]].float()
        probs_list.append(F.softmax(logits, dim=-1).to(torch.bfloat16).cpu())
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return probs_list


def run_search(d2: Path, dm: Path, out_path: Path, n_math: int, n_niah: int, steps: int, target: str = "s2", seed: int = 42, math_offset: int = 0):
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(dm), trust_remote_code=True)
    math_items, niah_items = build_search_data(tok, n_math, n_niah, math_offset)

    # target="s2": KL to Stage 2 next-token probs; target="gold": cross-entropy on the gold solution tokens
    math_teacher = None
    if target == "s2":
        print(f"[SEARCH] Caching Stage 2 math teacher probs ({len(math_items)} items)...", flush=True)
        math_teacher = cache_teacher_probs(str(d2), math_items)

    def math_loss(logits, mi):
        it = math_items[mi]
        if target == "gold":
            return F.cross_entropy(logits, it["ids"][0, it["start"] + 1:it["end"] + 1].to("cuda"))
        return F.kl_div(F.log_softmax(logits, dim=-1), math_teacher[mi].to("cuda", dtype=torch.float32), reduction="batchmean")
    print(f"[SEARCH] Caching Stage 3 NIAH guardrail probs ({len(niah_items)} items)...", flush=True)
    niah_teacher = cache_teacher_probs(str(dm), niah_items)

    # Load frozen Stage 3 model once for both searches
    model = AutoModelForCausalLM.from_pretrained(str(dm), trust_remote_code=True, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    for p in model.parameters():
        p.requires_grad_(False)
    enable_layer_checkpointing(model)  # LOWMEM

    # --- Search A: Pure Chantless off-switches on Stage 3 model (no Stage 2 weights) ---
    z_off = [torch.full((INTER_SIZE,), 3.0, device="cuda", requires_grad=True) for _ in TARGET_LAYERS]
    hooks = []
    for idx_l, li in enumerate(TARGET_LAYERS):
        down_mod = model.model.layers[li].mlp.down_proj
        def make_off_hook(z_param):
            def pre_hook(_m, args):
                m = torch.sigmoid(z_param).to(args[0].dtype).view(1, 1, -1)
                return (args[0] * m,)
            return pre_hook
        hooks.append(down_mod.register_forward_pre_hook(make_off_hook(z_off[idx_l])))

    opt = torch.optim.Adam(z_off, lr=0.2)
    rng = random.Random(seed)
    for step in range(steps):
        opt.zero_grad()
        m_idxs = rng.sample(range(len(math_items)), min(4, len(math_items)))
        loss_math_v = 0.0
        for mi in m_idxs:
            it = math_items[mi]
            logits = model(input_ids=it["ids"].to("cuda"), use_cache=False).logits[0, it["start"]:it["end"]].float()
            l = math_loss(logits, mi) / len(m_idxs)
            l.backward()
            loss_math_v += l.item()
            del logits, l
        ni = step % len(niah_items)
        nit = niah_items[ni]
        n_logits = guardrail_logits(model, nit)  # LOWMEM (checkpointed long forward)
        loss_niah = F.kl_div(F.log_softmax(n_logits, dim=-1), niah_teacher[ni].to("cuda", dtype=torch.float32), reduction="batchmean")
        (0.5 * loss_niah).backward()
        loss_niah_v = loss_niah.item()
        del n_logits, loss_niah
        opt.step()
        if step in (0, steps // 2, steps - 1):
            m_vals = torch.cat([torch.sigmoid(z).detach() for z in z_off])
            print(f"[OFF   step {step:2d}/{steps}] kl_math={loss_math_v:.4f} kl_niah={loss_niah_v:.4f} m_min={m_vals.min().item():.3f} m_mean={m_vals.mean().item():.3f}", flush=True)
    for h in hooks:
        h.remove()

    off_scores = torch.cat([torch.sigmoid(z).detach().cpu() for z in z_off])  # lowest = mute
    n_5pct = int(round(0.05 * len(off_scores)))
    off_5pct_flat = torch.argsort(off_scores)[:n_5pct].tolist()

    # --- Search B: Sparse Stage 2 -> Stage 3 neuron graft ---
    sd2 = load_file(str(d2 / "model.safetensors"))
    s2_mlps = {}
    for li in TARGET_LAYERS:
        pref = f"model.layers.{li}.mlp."
        s2_mlps[li] = (
            sd2[pref + "gate_proj.weight"].to("cuda", dtype=torch.bfloat16),
            sd2[pref + "up_proj.weight"].to("cuda", dtype=torch.bfloat16),
            sd2[pref + "down_proj.weight"].to("cuda", dtype=torch.bfloat16),
        )
    del sd2
    gc.collect()

    z_graft = [torch.full((INTER_SIZE,), -2.0, device="cuda", requires_grad=True) for _ in TARGET_LAYERS]
    orig_forwards = {}
    for idx_l, li in enumerate(TARGET_LAYERS):
        mlp = model.model.layers[li].mlp
        orig_forwards[li] = mlp.forward
        w_g2, w_u2, w_d2 = s2_mlps[li]
        z_param = z_graft[idx_l]
        def make_graft_fwd(m_mod, wg2, wu2, wd2, zp):
            def fwd(x):
                m = torch.sigmoid(zp).to(x.dtype).view(1, 1, -1)
                h3 = F.silu(m_mod.gate_proj(x)) * m_mod.up_proj(x)
                h2 = F.silu(F.linear(x, wg2)) * F.linear(x, wu2)
                return m_mod.down_proj(h3 * (1.0 - m)) + F.linear(h2 * m, wd2)
            return fwd
        mlp.forward = make_graft_fwd(mlp, w_g2, w_u2, w_d2, z_param)

    opt_g = torch.optim.Adam(z_graft, lr=0.25)
    rng = random.Random(seed)
    for step in range(steps):
        opt_g.zero_grad()
        m_idxs = rng.sample(range(len(math_items)), min(4, len(math_items)))
        loss_math_v = 0.0
        for mi in m_idxs:
            it = math_items[mi]
            logits = model(input_ids=it["ids"].to("cuda"), use_cache=False).logits[0, it["start"]:it["end"]].float()
            l = math_loss(logits, mi) / len(m_idxs)
            l.backward()
            loss_math_v += l.item()
            del logits, l
        ni = step % len(niah_items)
        nit = niah_items[ni]
        n_logits = guardrail_logits(model, nit)  # LOWMEM (checkpointed long forward)
        loss_niah = F.kl_div(F.log_softmax(n_logits, dim=-1), niah_teacher[ni].to("cuda", dtype=torch.float32), reduction="batchmean")
        (0.5 * loss_niah).backward()
        loss_niah_v = loss_niah.item()
        del n_logits, loss_niah
        opt_g.step()
        if step in (0, steps // 2, steps - 1):
            m_vals = torch.cat([torch.sigmoid(z).detach() for z in z_graft])
            print(f"[GRAFT step {step:2d}/{steps}] kl_math={loss_math_v:.4f} kl_niah={loss_niah_v:.4f} m_max={m_vals.max().item():.3f} m_mean={m_vals.mean().item():.3f}", flush=True)

    for li, f in orig_forwards.items():
        model.model.layers[li].mlp.forward = f

    graft_scores = torch.cat([torch.sigmoid(z).detach().cpu() for z in z_graft])  # highest = graft from S2
    n_20pct = int(round(0.20 * len(graft_scores)))
    order_g = torch.argsort(graft_scores, descending=True)
    graft_5pct_flat = order_g[:n_5pct].tolist()
    graft_20pct_flat = order_g[:n_20pct].tolist()
    rand_5pct_flat = random.Random(42).sample(range(len(graft_scores)), n_5pct)

    def to_layer_map(flat_idxs):
        mp = {str(li): [] for li in TARGET_LAYERS}
        for fi in flat_idxs:
            li = TARGET_LAYERS[fi // INTER_SIZE]
            mp[str(li)].append(fi % INTER_SIZE)
        return {k: sorted(v) for k, v in mp.items()}

    masks = {
        "model": MODEL, "rev_s2": REV_S2, "rev_main": REV_MAIN,
        "n_math": n_math, "n_niah": n_niah, "steps": steps, "target": target, "seed": seed, "math_offset": math_offset,
        "off_5pct": to_layer_map(off_5pct_flat),
        "graft_5pct": to_layer_map(graft_5pct_flat),
        "graft_20pct": to_layer_map(graft_20pct_flat),
        "random_5pct": to_layer_map(rand_5pct_flat),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(masks))
    for k in ("off_5pct", "graft_5pct", "graft_20pct", "random_5pct"):
        cnts = {li: len(masks[k][str(li)]) for li in TARGET_LAYERS}
        print(f"[MASK {k:11s}] per-layer counts={cnts} total={sum(cnts.values())}", flush=True)
    print(f"Search finished in {time.time()-t0:.1f}s -> {out_path}", flush=True)


def apply_mask_to_sd(name: str, layer_map: dict, sd2, sdm):
    sd = {k: v.clone() if any(k.startswith(f"model.layers.{li}.mlp.") for li in TARGET_LAYERS) else v for k, v in sdm.items()}
    for li_str, idxs in layer_map.items():
        if not idxs:
            continue
        pref = f"model.layers.{li_str}.mlp."
        t_idx = torch.tensor(idxs, dtype=torch.long)
        if name.startswith("off_"):
            sd[pref + "gate_proj.weight"][t_idx, :] = 0
            sd[pref + "up_proj.weight"][t_idx, :] = 0
        else:
            sd[pref + "gate_proj.weight"][t_idx, :] = sd2[pref + "gate_proj.weight"][t_idx, :]
            sd[pref + "up_proj.weight"][t_idx, :] = sd2[pref + "up_proj.weight"][t_idx, :]
            sd[pref + "down_proj.weight"][:, t_idx] = sd2[pref + "down_proj.weight"][:, t_idx]
    return sd


def run_eval(d2: Path, dm: Path, mask_path: Path, out_path: Path, n_gsm: int, n_samp: int, trials: int, smoke: bool, conds_arg=None):
    masks = json.loads(mask_path.read_text())
    tok = AutoTokenizer.from_pretrained(str(dm), trust_remote_code=True)
    ds_test = load_dataset("openai/gsm8k", "main", split="test")
    ds_train = load_dataset("openai/gsm8k", "main", split="train")
    n_g = 10 if smoke else n_gsm
    gsm_items = [{"idx": i, "question": ds_test[i]["question"], "gold": parse_gold(ds_test[i]["answer"])} for i in range(n_g)]
    gsm_prompts = [PREFIX + f"Question: {it['question']}\nAnswer:" for it in gsm_items]
    haystack = [ds_train[i]["question"] for i in range(1500)] if trials > 0 else []
    niah_tasks = build_niah_tasks(tok, haystack, LENGTHS, [0.5] if smoke else DEPTHS, 1 if smoke else trials) if trials > 0 else []

    conds = ["graft_5pct"] if smoke else (conds_arg or ["off_5pct", "graft_5pct", "graft_20pct", "random_5pct"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(out_path.read_text()) if (out_path.exists() and not smoke) else {
        "model": MODEL, "rev_s2": REV_S2, "rev_main": REV_MAIN, "n_gsm": n_g, "lengths": LENGTHS, "results": {}
    }

    work_dir = dm.parent / "work_sparse"
    for name in conds:
        if not smoke and name in data["results"]:
            continue
        t0 = time.time()
        sd2 = load_file(str(d2 / "model.safetensors"))
        sdm = load_file(str(dm / "model.safetensors"))
        merged = apply_mask_to_sd(name, masks[name], sd2, sdm)
        del sd2, sdm
        gc.collect()
        write_dir(dm, work_dir, merged)
        del merged
        gc.collect()
        if niah_tasks:
            gsm_recs, niah_recs = eval_both(str(work_dir), gsm_prompts, gsm_items, niah_tasks, n_samp)
        else:
            gsm_recs, niah_recs = eval_rev(str(work_dir), gsm_prompts, gsm_items, n_samp, False, prefix_cache=False), []
        shutil.rmtree(work_dir, ignore_errors=True)
        g = sum(r["greedy"]["ok"] for r in gsm_recs)
        s = sum(r["sampled_correct"] for r in gsm_recs)
        by_len = {L: f"{sum(r['ok'] for r in niah_recs if r['length']==L)}/{sum(1 for r in niah_recs if r['length']==L)}" for L in LENGTHS}
        print(f"[{name:12s}] gsm_g={g}/{n_g} ({100*g/n_g:4.1f}%) gsm_s={s}/{n_g*n_samp} ({100*s/(n_g*n_samp):4.1f}%) niah={by_len} in {time.time()-t0:.1f}s", flush=True)
        if not smoke:
            data["results"][name] = {"gsm": gsm_recs, "niah": niah_recs}
            out_path.write_text(json.dumps(data))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["search", "eval"], required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n_math", type=int, default=30)
    ap.add_argument("--n_niah", type=int, default=3)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--n_gsm", type=int, default=200)
    ap.add_argument("--n_samp", type=int, default=3)
    ap.add_argument("--trials", type=int, default=4)
    ap.add_argument("--conds", nargs="+", default=None)
    ap.add_argument("--target", choices=["s2", "gold"], default="s2")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--math_offset", type=int, default=0)
    ap.add_argument("--masks", default="outputs/olmicro14b_sparse_mlp_masks.json")
    ap.add_argument("--out", default="outputs/olmicro14b_sparse_mlp_eval.json")
    ap.add_argument("--cache", default="/tmp/tradeoff_cache")
    a = ap.parse_args()

    cache = Path(a.cache)
    d2, dm = cache / "s2", cache / "main"
    snapshot_download(MODEL, revision=REV_S2, local_dir=str(d2))
    snapshot_download(MODEL, revision=REV_MAIN, local_dir=str(dm))

    if a.mode == "search":
        run_search(d2, dm, Path(a.masks), 6 if a.smoke else a.n_math, 1 if a.smoke else a.n_niah, 4 if a.smoke else a.steps, a.target, a.seed, a.math_offset)
    else:
        run_eval(d2, dm, Path(a.masks), Path(a.out), a.n_gsm, a.n_samp, a.trials, a.smoke, a.conds)


if __name__ == "__main__":
    main()
