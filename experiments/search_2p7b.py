# Searches at 2.7B with the same code and settings as the original edits. Usage: search.py OLD M OUT
import sys, json, time
from pathlib import Path
import sparse_mlp_switches as sm
sm.INTER_SIZE = 12288
old, m, out = map(Path, sys.argv[1:4])
from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # must use the same fast path as the originals
ref = json.loads((old/"masks.json").read_text())["bigA"]
units = lambda k: {(l, i) for l, ix in k.items() for i in ix}
for name, seed, off, guard in [("repA", 42, 0, .5), ("C", 19, 60, .5), ("D", 83, 90, .5), ("E", 137, 120, .5), ("noA", 42, 0, 0.), ("noB", 7, 30, 0.)]:
    t = time.time()
    k = sm.run_search(m/"s2", m/"main", None, 30, 3, 40, target="s2", seed=seed, math_offset=off, lr=.25, guard=guard)["graft_20pct"]
    assert sum(map(len, k.values())) == 9830
    with (out/f"mask_{name}.json").open("x") as f: json.dump(k, f)
    print("SEARCH", name, seed, off, guard, "overlap with bigA", len(units(k) & units(ref)), "of 9830", round(time.time()-t), "s", flush=True)
    if name == "repA": assert len(units(k) & units(ref)) >= .9*9830, "replication gate failed"
