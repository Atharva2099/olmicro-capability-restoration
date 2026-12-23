# matched_controls.py with the low-memory search variant: identical, except load_harness imports sparse_lowmem
# (activation-checkpointed guardrail forward) in place of the repo's sparse_mlp_switches. Thin wrapper so the two never drift.
#   uv run python matched_lowmem.py --mode rank --size 2.7b ...   (same args as matched_controls.py)
import sys, argparse
from pathlib import Path
import matched_controls as mc

HERE = str(Path(__file__).parent)


def load_harness(repo):
    sys.path.insert(0, HERE)  # sparse_lowmem lives next to this file
    sys.path.insert(0, repo)  # eval_gsm8k_vllm / tradeoff_main come from the repo (sparse_lowmem imports them)
    import eval_gsm8k_vllm as ev, sparse_lowmem as sm, tradeoff_main as tm
    mc.H = argparse.Namespace(ev=ev, sm=sm, tm=tm)


mc.load_harness = load_harness

if __name__ == "__main__":
    mc.main()
