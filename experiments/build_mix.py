# Whole-model weighted averages. Usage: build_mix.py OLD OUT 14b|27b PERCENT_EARLIER
import sys, torch
from pathlib import Path
from safetensors.torch import load_file
import matched_controls as mc
old, out, size, pct = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
mc.load_harness(".")
e, f = [old/"setup3/models"/size/k for k in ("s2", "main")]
E, F = [load_file(str(d/"model.safetensors")) for d in (e, f)]
assert E.keys() == F.keys()
a = pct/100
sd = {k: (a*E[k].float()+(1-a)*F[k].float()).to(F[k].dtype).contiguous() for k in F}
mc.H.tm.write_dir(f, out/f"model_{size}_m{pct}", sd)
print("BUILT", size, pct, flush=True)
