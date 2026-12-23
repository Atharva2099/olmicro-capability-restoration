# 50:50 weight-average control: out = 0.5*stage2_end + 0.5*main, for local Olmicro 1.4B / 2.7B full-model dirs.
# Config/tokenizer/etc. are copied from MAIN. Lazy per-tensor reads (safetensors safe_open), fp32 math per tensor,
# output cast back to source dtype and written as ~2GB shards, so peak RAM ~ one shard (not the whole model).
# Safety: refuses to touch an existing --out; builds in <out>.partial (finished shards are kept, rerun resumes),
# then renames to <out> only after the final verification passes.
# Usage: uv run --with torch --with safetensors python average_control.py --s2 DIR --main DIR --out NEW_DIR [--alpha 0.5] [--shard-gb 2]
import argparse, json, shutil, sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SKIP = {"model.safetensors", "model.safetensors.index.json", "SHA256SUMS"}


def index(d: Path):
    """key -> (file, dtype, shape, nbytes) from safetensors headers only (no tensor data read)."""
    out = {}
    files = sorted(d.glob("*.safetensors"))
    assert files, f"no .safetensors in {d}"
    for f in files:
        with safe_open(str(f), "pt") as sf:
            for k in sf.keys():
                sl = sf.get_slice(k)
                assert k not in out, f"duplicate key {k} in {d}"
                out[k] = (f, sl.get_dtype(), tuple(sl.get_shape()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s2", required=True, type=Path, help="local stage2-end full model dir")
    ap.add_argument("--main", required=True, type=Path, help="local main full model dir (config/tokenizer source)")
    ap.add_argument("--out", required=True, type=Path, help="new output dir (must not exist)")
    ap.add_argument("--alpha", type=float, default=0.5, help="weight on MAIN (0.5 = 50:50)")
    ap.add_argument("--shard-gb", type=float, default=2.0)
    a = ap.parse_args()

    out, part = a.out, a.out.with_name(a.out.name + ".partial")
    if out.exists():
        sys.exit(f"refusing: {out} already exists (never overwrite)")

    i2, im = index(a.s2), index(a.main)
    assert set(i2) == set(im), f"key mismatch: only_s2={sorted(set(i2)-set(im))[:5]} only_main={sorted(set(im)-set(i2))[:5]}"
    for k in i2:
        assert i2[k][1] == im[k][1], f"dtype mismatch {k}: {i2[k][1]} vs {im[k][1]}"
        assert i2[k][2] == im[k][2], f"shape mismatch {k}: {i2[k][2]} vs {im[k][2]}"
    print(f"{len(i2)} keys; names/dtypes/shapes match")

    # deterministic shard plan from sorted keys (so resume is consistent)
    limit, shards, cur, cur_b = int(a.shard_gb * 1e9), [], [], 0
    for k in sorted(i2):
        n = 1
        for s in i2[k][2]:
            n *= s
        b = n * {"F32": 4, "BF16": 2, "F16": 2, "F64": 8}.get(i2[k][1], 4)
        if cur and cur_b + b > limit:
            shards.append(cur); cur, cur_b = [], 0
        cur.append(k); cur_b += b
    if cur:
        shards.append(cur)

    part.mkdir(parents=True, exist_ok=True)
    wmap, total = {}, 0
    handles = {}
    def get(f):
        if f not in handles:
            handles[f] = safe_open(str(f), "pt")
        return handles[f]

    for si, keys in enumerate(shards):
        name = f"model-{si+1:05d}-of-{len(shards):05d}.safetensors"
        for k in keys:
            wmap[k] = name
        if (part / name).exists():
            print(f"shard {name}: exists, skipping (resume)")
            continue
        sd = {}
        for k in keys:
            t2, tm = get(i2[k][0]).get_tensor(k), get(im[k][0]).get_tensor(k)
            if t2.is_floating_point():
                sd[k] = ((1 - a.alpha) * t2.float() + a.alpha * tm.float()).to(t2.dtype).contiguous()
            else:
                assert torch.equal(t2, tm), f"non-floating tensor differs: {k}"
                sd[k] = tm.clone()
        tmp = part / (name + ".tmp")
        save_file(sd, str(tmp), metadata={"format": "pt"})
        tmp.rename(part / name)
        print(f"shard {name}: {len(keys)} tensors")
        del sd

    for k in i2:
        n = 1
        for s in i2[k][2]:
            n *= s
        total += n * get(i2[k][0]).get_tensor(k).element_size()
    (part / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": wmap}, indent=2))
    for f in a.main.iterdir():
        if f.is_file() and f.name not in SKIP and not f.name.endswith(".safetensors"):
            shutil.copy2(f, part / f.name)
    (part / "average_control.json").write_text(json.dumps(
        {"s2": str(a.s2), "main": str(a.main), "alpha_main": a.alpha, "n_keys": len(i2), "n_shards": len(shards)}, indent=2))

    # verify output: keys/shapes/dtypes, and spot-check the first float tensor of each shard
    io = index(part)
    assert set(io) == set(i2), "output key mismatch"
    for k in io:
        assert io[k][1:] == i2[k][1:], f"output dtype/shape mismatch {k}"
    for keys in shards:
        k = next((k for k in keys if i2[k][1] in ("F32", "BF16", "F16")), None)
        if k is None:
            continue
        exp = ((1 - a.alpha) * get(i2[k][0]).get_tensor(k).float() + a.alpha * get(im[k][0]).get_tensor(k).float())
        got = get(io[k][0]).get_tensor(k).float()
        assert torch.allclose(got, exp, rtol=1e-2, atol=1e-3), f"spot check failed {k}"
    part.rename(out)
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
