# transfer_long.py + an "average" condition (50:50 weight average of Stage 2 end and main, built by average_checked.py).
# Everything else is identical to transfer_long.py (tasks, seeds, blocks, conditions, masks, scorers, metrics, resume checks);
# the only changes are marked "AVG". The average weights must already exist in <cache>/average (next to <cache>/main and <cache>/s2).
# Same VERSION and --out default as transfer_long.py, so a run extends the existing output file (paired vs main_base); no item is resampled.
#
# Long-context part of transfer_checked.py ONLY (niah passkey + vt variable tracking, 32k/62k, two fillers).
# Task generation, seeds, blocks, conditions and masks are unchanged from transfer_checked.py; selection flags only filter
# AFTER all tasks are built (the RNG is shared across lengths, so building a subset would change the tasks).
# Changes vs transfer_checked.py:
#   vt generation is NOT stopped on newline: all 64 tokens kept, full text stored exactly in "gen".
#     primary metric  (ok, frac)           = names found in the first line of gen (text before the first "\n"),
#                                            identical to the legacy stop=["\n"] run (same substring rule: `n in text`).
#     secondary metric(ok_full, frac_full) = names found anywhere in the full 64-token completion.
#   niah keeps the legacy stop=["\n","."], max_tokens=16, scorer unchanged.
#   per-item prompt sha256 stored; resume re-checks counts, hashes, keys and re-scores stored gens before continuing.
# Usage:  uv run python transfer_long_avg.py --conds average            # only the average condition, resumes into --out
#         uv run python transfer_long_avg.py --smoke --conds average    # tiny run, nothing saved
# Run from src/pythia-neuron-growth (or set OLMICRO_SRC). Heavy imports are lazy so the scorers can be tested without GPU.
import argparse, gc, hashlib, json, math, os, random, re, sys, time
from pathlib import Path

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
if os.environ.get("OLMICRO_SRC"):
    sys.path.insert(0, os.environ["OLMICRO_SRC"])

VERSION = "transfer_long_v1"  # unchanged on purpose: same tasks, so results can be added to the existing file
LONG = [32000, 62000]
SMOKE_LENGTHS = [4000, 62000]
SMOKE_CONDS = ["main_base", "graft_20pct", "mlp_only_100pct"]
CONDS = ["s2_base", "main_base", "graft_20pct", "graft_20pct_seed2", "random_20pct", "mlp_only_100pct", "average"]  # AVG: + average
FILLERS = ["existing", "novel"]
VT_TOKENS = 64
NIAH_KEYS = {"length", "depth", "trial", "pred", "ok", "decoy", "gen", "target", "prompt_toks", "finish", "prompt_sha"}
VT_KEYS = {"length", "trial", "frac", "ok", "frac_full", "ok_full", "first_line", "gen", "n_gen_toks", "target", "prompt_toks", "finish", "prompt_sha"}


# ---------- scoring ----------
def score_niah(it, text):  # unchanged from transfer_checked.py
    m = re.search(r"\b(\d{6})\b", text)
    pred = m.group(1) if m else None
    return {"length": it["length"], "depth": it["depth"], "trial": it["trial"], "pred": pred, "ok": pred == it["code"], "decoy": pred in it["decoy_codes"], "gen": text.strip()[:60]}


def score_vt(it, text):
    # text = the FULL generation (not newline-stopped). Legacy run used stop=["\n"], i.e. text.split("\n")[0].
    first = text.split("\n", 1)[0]
    got, got_full = sum(n in first for n in it["names"]), sum(n in text for n in it["names"])
    return {"length": it["length"], "trial": it["trial"], "frac": got / 5, "ok": got == 5, "frac_full": got_full / 5, "ok_full": got_full == 5, "first_line": first}


def item_sha(it):
    target = it.get("names", it.get("code"))
    return hashlib.sha256((it["prompt"] + "\0" + json.dumps(target)).encode()).hexdigest()


def block_sha(items):
    return hashlib.sha256("".join(item_sha(i) for i in items).encode()).hexdigest()


# ---------- resume validation ----------
def validate_block(key, recs, items, scorer):
    assert len(recs) == len(items), f"{key}: {len(recs)} stored vs {len(items)} items"
    is_vt = "vt/" in key
    need = VT_KEYS if is_vt else NIAH_KEYS
    for i, (r, it) in enumerate(zip(recs, items)):
        assert need <= set(r), f"{key}[{i}]: missing keys {sorted(need - set(r))}"
        assert r["prompt_sha"] == item_sha(it), f"{key}[{i}]: prompt/target hash differs from regenerated task"
        assert isinstance(r["gen"], str) and r["finish"] is not None, f"{key}[{i}]: bad gen/finish"
        new = scorer(it, r["gen"])
        if not is_vt:
            new.pop("gen")  # stored gen is the full text, scorer's is stripped/truncated
        for k, v in new.items():
            assert r[k] == v, f"{key}[{i}]: stored {k}={r[k]!r} != rescored {v!r}"
        if is_vt:
            assert r["n_gen_toks"] <= VT_TOKENS, f"{key}[{i}]: {r['n_gen_toks']} gen toks"


def validate_results(results, blocks):
    for c, per in results.items():
        assert c in CONDS, f"unknown condition in output: {c}"
        for key, recs in per.items():
            assert key in blocks, f"{c}: unknown block {key}"
            validate_block(f"{c}/{key}", recs, blocks[key][0], blocks[key][2])


def select(blocks, lengths, fillers, tasks):
    return [k for k in blocks if k.split("/")[0] in tasks and k.split("/")[1] in fillers and int(k.split("/")[2]) in lengths]


# ---------- novel filler ----------
def novel_haystack(n=3000, seed=0):
    from datasets import load_dataset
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
    """{key: (items, SamplingParams, scorer)}; always builds every length/filler so tasks never depend on the selection."""
    from datasets import load_dataset
    from vllm import SamplingParams
    from broad_eval import vt_tasks
    from tradeoff_main import DEPTHS, build_niah_tasks
    smoke = a.smoke
    lengths = SMOKE_LENGTHS if smoke else LONG
    depths = [0.5] if smoke else DEPTHS
    trials = 1 if smoke else a.niah_per_depth
    n_vt = 2 if smoke else a.vt_n
    blocks = {}
    gsm_hay = [r["question"] for r in load_dataset("openai/gsm8k", "main", split="train").select(range(1500))]
    fillers = {"existing": (gsm_hay, 42, 7), "novel": (novel_haystack(300 if smoke else 3000), 142, 107)}
    for fname, (hay, s_n, s_v) in fillers.items():
        niah = build_niah_tasks(tok, hay, lengths, depths, trials, seed=s_n)
        vt = vt_tasks(tok, hay, lengths, n_vt, seed=s_v)
        for L in lengths:
            blocks[f"niah/{fname}/{L}"] = ([t for t in niah if t["length"] == L], SamplingParams(temperature=0.0, max_tokens=16, stop=["\n", "."]), score_niah)
            blocks[f"vt/{fname}/{L}"] = ([t for t in vt if t["length"] == L], SamplingParams(temperature=0.0, max_tokens=VT_TOKENS), score_vt)  # NO newline stop
    for L in lengths:  # item counts: every block must hold exactly the expected number of paired items
        for fname in fillers:
            for k, n in ((f"niah/{fname}/{L}", trials * len(depths)), (f"vt/{fname}/{L}", n_vt)):
                assert len(blocks[k][0]) == n, (k, len(blocks[k][0]), n)
    return blocks


# ---------- conditions ----------
def make_masks(a):
    from sparse_mlp_switches import INTER_SIZE, TARGET_LAYERS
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


def make_recs(items, outs, scorer):
    recs = []
    for it, o in zip(items, outs):
        c = o.outputs[0]
        rec = {**scorer(it, c.text), "prompt_toks": len(o.prompt_token_ids), "finish": c.finish_reason, "target": it.get("names", it.get("code")),
               "gen": c.text, "prompt_sha": item_sha(it)}  # gen = exact generated text (not stripped/truncated)
        if "first_line" in rec:
            rec["n_gen_toks"] = len(c.token_ids)
        recs.append(rec)
    assert len(recs) == len(items)
    return recs


def run_condition(name, mdir, blocks, todo, store, smoke):
    import torch
    from vllm import LLM
    llm = LLM(model=mdir, tokenizer=mdir, trust_remote_code=True, dtype="bfloat16", mamba_ssm_cache_dtype="float32",
              max_model_len=65536, enable_prefix_caching=False, gpu_memory_utilization=0.9)
    for key in todo:
        items, sp, scorer = blocks[key]
        t0 = time.time()
        outs = llm.generate([it["prompt"] for it in items], sp, use_tqdm=False)
        recs = make_recs(items, outs, scorer)
        validate_block(f"{name}/{key}", recs, items, scorer)
        store(key, recs)
        is_vt = key.startswith("vt/")
        extra = f" ok_full={100*sum(r['ok_full'] for r in recs)/len(recs):5.1f}% empty_gen={sum(not r['gen'].strip() for r in recs)}" if is_vt else ""
        print(f"[{name:18s}] {key:22s} acc={100*sum(r['ok'] for r in recs)/len(recs):5.1f}% n={len(recs)}{extra} in {time.time()-t0:.0f}s", flush=True)
        if smoke:
            fields = ("length", "trial", "ok", "finish", "prompt_toks") + (("n_gen_toks", "ok_full", "first_line", "gen") if is_vt else ("pred", "gen"))
            for r in recs:
                print("  SMOKE", {k: r[k] for k in fields}, flush=True)
    del llm; gc.collect(); torch.cuda.empty_cache()


# ---------- summary (paired vs main_base) ----------
def sign_test_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def summarize(results, ref="main_base"):
    keys = sorted({k for r in results.values() for k in r})
    print(f"\nAccuracy % (ok = first line for vt); '+x/-y' = items cond got right/wrong that {ref} got wrong/right; p = exact two-sided sign test")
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
                line += f"  mean_frac={100*sum(x['frac'] for x in r)/len(r):.1f}%  | full: ok={100*sum(x['ok_full'] for x in r)/len(r):.1f}% mean_frac={100*sum(x['frac_full'] for x in r)/len(r):.1f}%"
            print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="tiny run (lengths 4000/62000, 1 depth, 1 niah trial, 2 vt) on main_base/graft_20pct/mlp_only_100pct (or --conds), nothing saved")
    ap.add_argument("--niah_per_depth", type=int, default=20, help="x5 depths = 100 per length")
    ap.add_argument("--vt_n", type=int, default=100, help="variable-tracking items per length")
    ap.add_argument("--conds", nargs="+", default=None, choices=CONDS, help="default: all seven incl. average (smoke: main_base graft_20pct mlp_only_100pct)")
    ap.add_argument("--lengths", nargs="+", type=int, default=None, help="subset filter, e.g. 62000 (default all; smoke lengths are 4000 62000)")
    ap.add_argument("--fillers", nargs="+", default=FILLERS, choices=FILLERS)
    ap.add_argument("--tasks", nargs="+", default=["niah", "vt"], choices=["niah", "vt"])
    ap.add_argument("--masks1", default="outputs/olmicro14b_sparse_mlp_masks.json")
    ap.add_argument("--masks2", default="outputs/olmicro14b_sparse_mlp_masks_seed2.json")
    ap.add_argument("--out", default="outputs/olmicro14b_transfer_long_eval.json")
    ap.add_argument("--cache", default="/tmp/tradeoff_cache", help="holds main/, s2/ and (for average) average/")
    ap.add_argument("--summary_only", action="store_true", help="print paired summary from --out and exit")
    a = ap.parse_args()
    out = Path(a.out)
    if a.summary_only:
        return summarize(json.loads(out.read_text())["results"])

    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from transformers import AutoTokenizer
    from sparse_mlp_switches import apply_mask_to_sd
    from tradeoff_main import MODEL, REV_MAIN, REV_S2, write_dir

    cache = Path(a.cache); d2, dm = cache / "s2", cache / "main"
    snapshot_download(MODEL, revision=REV_S2, local_dir=str(d2))
    snapshot_download(MODEL, revision=REV_MAIN, local_dir=str(dm))
    tok = AutoTokenizer.from_pretrained(str(dm), trust_remote_code=True)
    blocks = build_blocks(tok, a)
    lengths = a.lengths or (SMOKE_LENGTHS if a.smoke else LONG)
    assert set(lengths) <= {int(k.split("/")[2]) for k in blocks}, f"--lengths {lengths} not among built lengths"
    sel = select(blocks, lengths, a.fillers, a.tasks)
    conds = a.conds or (SMOKE_CONDS if a.smoke else CONDS)
    masks = make_masks(a)
    if "average" in conds:
        average_dir(dm)  # AVG: fail fast, before any GPU work

    # settings cover ALL blocks (not the selection) so any selection can resume the same file
    ident = {"model": MODEL, "rev_s2": REV_S2, "rev_main": REV_MAIN,
             "settings": {"version": VERSION, "smoke": a.smoke, "niah_per_depth": a.niah_per_depth, "vt_n": a.vt_n, "vt_max_tokens": VT_TOKENS,
                          "blocks": {k: {"n": len(v[0]), "sha": block_sha(v[0])} for k, v in blocks.items()}}}
    out.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(out.read_text()) if out.exists() and not a.smoke else {**ident, "results": {}}
    assert all(data.get(k) == v for k, v in ident.items()), "model/revisions/settings/task hashes differ from existing output; use a new --out"
    results = data["results"]
    validate_results(results, blocks)
    print(f"resume check ok: {sum(len(v) for v in results.values())} stored (cond, block) results validated", flush=True)

    def saver(name):
        def store(key, recs):
            if a.smoke:
                return
            results.setdefault(name, {})[key] = recs
            temp = out.with_name(out.name + ".tmp")
            temp.write_text(json.dumps(data))
            temp.replace(out)
        return store

    work = dm.parent / "work_transfer"
    for name in conds:
        todo = [k for k in sel if a.smoke or k not in results.get(name, {})]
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
        run_condition(name, mdir, blocks, todo, saver(name), a.smoke)
    if not a.smoke:
        summarize(results)


if __name__ == "__main__":
    main()
