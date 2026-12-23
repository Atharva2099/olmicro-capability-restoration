# Write edited weights. Usage: build.py OLD OUT average|C|D|E|noA|noB
import sys, json, torch
from pathlib import Path
from safetensors.torch import load_file
import matched_controls as mc
old, out, name = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
mc.load_harness("."); h = mc.H
e, f = old/"setup3/models/27b/s2", old/"setup3/models/27b/main"
E, F = [load_file(str(d/"model.safetensors")) for d in (e, f)]
if name == "average": sd = {k: ((E[k].float()+F[k].float())/2).to(F[k].dtype).contiguous() for k in F}
else: sd = h.sm.apply_mask_to_sd("graft", json.loads((out/f"mask_{name}.json").read_text()), E, F)
h.tm.write_dir(f, out/f"model_{name}", sd)
print("BUILT", name, flush=True)
