# Bidirectional component weight-swap between Olmicro-1.4B S2-end and S3-5k (with coupled peri-norms).
import argparse, gc, json, os, random, re, shutil, time
from pathlib import Path

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

import torch
from datasets import load_dataset
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file
from eval_gsm8k_vllm import PREFIX, eval_rev, parse_gold

MODEL = "allenai/olmicro-1.4b-base"
REV_S2 = "stage2-step0011921"
REV_S3 = "stage3-step0005000"
FULL_LAYERS = {4, 9, 14, 19}
GROUPS = ["linear_attn", "full_attn", "mlp", "other"]


def layer_idx(k: str):
    m = re.search(r"model\.layers\.(\d+)\.", k)
    return int(m.group(1)) if m else None


def classify_key(k: str) -> str:
    # Keep each sub-block coupled with its own peri-norms (pre + post LayerNorm).
    if ".mlp." in k or ".ffn_layernorm." in k or ".post_feedforward_layernorm." in k:
        return "mlp"
    li = layer_idx(k)
    if ".linear_attn." in k or (li is not None and li not in FULL_LAYERS and (".input_layernorm." in k or ".post_attention_layernorm." in k)):
        return "linear_attn"
    if ".self_attn." in k or (li is not None and li in FULL_LAYERS and (".input_layernorm." in k or ".post_attention_layernorm." in k)):
        return "full_attn"
    return "other"


def subblock_id(k: str):
    li = layer_idx(k)
    if li is None:
        return None
    if ".mlp." in k or ".ffn_layernorm." in k or ".post_feedforward_layernorm." in k:
        return f"L{li}_mlp"
    return f"L{li}_attn"


def weight_diff_stats(sd2, sd3):
    assert set(sd2.keys()) == set(sd3.keys()), "State dict key mismatch"
    grp = {g: {"n_tensors": 0, "n_params": 0, "l2_base_sq": 0.0, "l2_diff_sq": 0.0} for g in GROUPS}
    per_tensor = []
    for k in sd2:
        g = classify_key(k)
        w2, w3 = sd2[k].float(), sd3[k].float()
        n = w2.numel()
        b_sq = float((w2 * w2).sum().item())
        d_sq = float(((w3 - w2) ** 2).sum().item())
        grp[g]["n_tensors"] += 1
        grp[g]["n_params"] += n
        grp[g]["l2_base_sq"] += b_sq
        grp[g]["l2_diff_sq"] += d_sq
        rel = (d_sq ** 0.5) / max(b_sq ** 0.5, 1e-12)
        rms = (d_sq / n) ** 0.5
        per_tensor.append({"key": k, "group": g, "n_params": n, "rel_l2": round(rel, 6), "rms_diff": round(rms, 6)})
    summary = {}
    for g, v in grp.items():
        summary[g] = {
            "n_tensors": v["n_tensors"],
            "n_params": v["n_params"],
            "rel_l2": round((v["l2_diff_sq"] ** 0.5) / max(v["l2_base_sq"] ** 0.5, 1e-12), 6),
            "rms_diff": round((v["l2_diff_sq"] / max(v["n_params"], 1)) ** 0.5, 6),
        }
    per_tensor.sort(key=lambda x: x["rel_l2"], reverse=True)
    return {"groups": summary, "all_tensors": per_tensor}


def write_merged_dir(template_dir: Path, out_dir: Path, sd):
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    for f in template_dir.iterdir():
        if f.name not in ("model.safetensors", "SHA256SUMS") and f.is_file():
            shutil.copy2(f, out_dir / f.name)
    save_file(sd, str(out_dir / "model.safetensors"), metadata={"format": "pt"})


def pick_random_55pct_subblocks(sd2, seed=42):
    # Pick intact sub-blocks (each with its paired norms) randomly until matching MLP+norms param count.
    target = sum(sd2[k].numel() for k in sd2 if classify_key(k) == "mlp")
    blocks = {}
    for k, v in sd2.items():
        bid = subblock_id(k)
        if bid is not None:
            blocks[bid] = blocks.get(bid, 0) + v.numel()
    names = sorted(blocks.keys())
    random.Random(seed).shuffle(names)
    chosen, total = set(), 0
    for b in names:
        if total + blocks[b] <= target + 20_000_000:
            chosen.add(b)
            total += blocks[b]
        if total >= target - 15_000_000:
            break
    return chosen, total, target


def make_sd(name: str, sd2, sd3):
    if name == "break_none":
        return {k: sd2[k] for k in sd2}, "s2", {}
    if name == "blend_50_50":
        return {k: ((sd2[k].float() + sd3[k].float()) * 0.5).to(sd2[k].dtype) for k in sd2}, "s2", {}
    if name in ("break_mlp_with_norms", "break_mlp_nocache"):
        return {k: (sd3[k] if classify_key(k) == "mlp" else sd2[k]) for k in sd2}, "s2", {}
    if name == "fix_mlp_with_norms":
        return {k: (sd2[k] if classify_key(k) == "mlp" else sd3[k]) for k in sd3}, "s3", {}
    ranges = {
        "early_0_9": range(0, 10), "late_10_19": range(10, 20),
        "0_4": range(0, 5), "5_9": range(5, 10),
        "0_3": range(0, 4), "L4": range(4, 5),
    }
    if any(name.endswith(f"_{suf}") for suf in ranges):
        mode, suf = name.split("_", 1)
        assert mode in ("fix", "break")
        layers = set(ranges[suf])
        base, donor, tpl = (sd3, sd2, "s3") if mode == "fix" else (sd2, sd3, "s2")
        sd = {k: (donor[k] if layer_idx(k) in layers else base[k]) for k in base}
        return sd, tpl, {"layers": sorted(layers), "swapped_params": sum(base[k].numel() for k in base if layer_idx(k) in layers)}
    if name == "break_random_55pct":
        chosen, total, target = pick_random_55pct_subblocks(sd2, seed=42)
        sd = {k: (sd3[k] if subblock_id(k) in chosen else sd2[k]) for k in sd2}
        return sd, "s2", {"chosen_subblocks": sorted(chosen), "swapped_params": total, "target_mlp_params": target}
    mode, grp = name.split("_", 1)
    assert mode in ("fix", "break") and grp in GROUPS
    base, donor, tpl = (sd3, sd2, "s3") if mode == "fix" else (sd2, sd3, "s2")
    return {k: (donor[k] if classify_key(k) == grp else base[k]) for k in base}, tpl, {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--controls", action="store_true")
    ap.add_argument("--depth", action="store_true")
    ap.add_argument("--depth2", action="store_true")
    ap.add_argument("--depth3", action="store_true")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--n_samp", type=int, default=3)
    ap.add_argument("--out", default="outputs/olmicro14b_swap_controls.json")
    ap.add_argument("--cache", default="/tmp/swap_cache")
    a = ap.parse_args()

    cache = Path(a.cache)
    d2, d3 = cache / "s2", cache / "s3"
    snapshot_download(MODEL, revision=REV_S2, local_dir=str(d2))
    snapshot_download(MODEL, revision=REV_S3, local_dir=str(d3))
    sd2 = load_file(str(d2 / "model.safetensors"))
    sd3 = load_file(str(d3 / "model.safetensors"))
    diff = weight_diff_stats(sd2, sd3)
    del sd2, sd3
    gc.collect()
    print("WEIGHT DIFF (norms coupled):", json.dumps(diff["groups"]), flush=True)

    ds = load_dataset("openai/gsm8k", "main", split="test")
    n_eval = 10 if a.smoke else a.n
    items = [{"idx": i, "question": ds[i]["question"], "gold": parse_gold(ds[i]["answer"])} for i in range(n_eval)]
    prompts = [PREFIX + f"Question: {it['question']}\nAnswer:" for it in items]

    if a.smoke:
        conds = ["break_none"]
    elif a.controls:
        conds = ["break_none", "break_mlp_with_norms", "fix_mlp_with_norms", "break_random_55pct", "break_mlp_nocache"]
    elif a.depth:
        conds = ["break_early_0_9", "break_late_10_19", "fix_early_0_9", "fix_late_10_19"]
    elif a.depth2:
        conds = ["break_0_4", "break_5_9", "fix_0_4", "fix_5_9"]
    elif a.depth3:
        conds = ["break_0_3", "break_L4", "fix_0_3", "fix_L4"]
    else:
        conds = ["blend_50_50"] + [f"fix_{g}" for g in GROUPS] + [f"break_{g}" for g in GROUPS]

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(out_path.read_text()) if (out_path.exists() and not a.smoke) else {
        "model": MODEL, "rev_s2": REV_S2, "rev_s3": REV_S3, "n": n_eval, "n_samp": a.n_samp,
        "weight_diff": diff, "meta": {}, "results": {}
    }

    work_dir = cache / "work"
    for name in conds:
        if not a.smoke and name in data["results"]:
            continue
        t0 = time.time()
        sd2 = load_file(str(d2 / "model.safetensors"))
        sd3 = load_file(str(d3 / "model.safetensors"))
        merged, tpl, extra = make_sd(name, sd2, sd3)
        del sd2, sd3
        gc.collect()
        write_merged_dir(d2 if tpl == "s2" else d3, work_dir, merged)
        del merged
        gc.collect()
        use_cache = (name != "break_mlp_nocache")
        recs = eval_rev(str(work_dir), prompts, items, a.n_samp, False, prefix_cache=use_cache)
        shutil.rmtree(work_dir, ignore_errors=True)
        g = sum(r["greedy"]["ok"] for r in recs)
        s = sum(r["sampled_correct"] for r in recs)
        print(f"[{name:22s}] n={n_eval:3d} greedy={g}/{n_eval} ({100*g/n_eval:5.1f}%) sampled={s}/{n_eval*a.n_samp} ({100*s/(n_eval*a.n_samp):5.1f}%) in {time.time()-t0:.1f}s", flush=True)
        if not a.smoke:
            data["results"][name] = recs
            data["meta"][name] = {"template": tpl, "prefix_cache": use_cache, **extra}
            out_path.write_text(json.dumps(data))


if __name__ == "__main__":
    main()