# Experiments

Last updated: 2026-12-23

The code behind the paper, kept as it was run. You need Linux, Python 3.12 and a CUDA GPU with bfloat16 support.

## Try the main search

Run these from this folder. The models and data download on first use.

```bash
uv venv --python 3.12
uv pip install -r requirements.txt

# quick check
uv run --no-project python search_1p4b.py --mode search --smoke --masks outputs/smoke.json

# pick the units (the paper's first 1.4B search)
uv run --no-project python search_1p4b.py --mode search --seed 42 --math_offset 0 --masks outputs/units.json

# copy them and score all 1,319 GSM8K problems
uv run --no-project python search_1p4b.py --mode eval --n_gsm 1319 --trials 0 --conds graft_20pct --masks outputs/units.json --out outputs/scores.json
```

For the second search, use `--seed 7 --math_offset 30`. A repeat won't pick exactly the same units. The lists used in the paper are in [`../results`](../results).

## What each script does

**Finding the drop**

| Script | Job |
|---|---|
| `eval_gsm8k_vllm.py` | Scores the released models on GSM8K |
| `swap_stage3.py` | Swaps whole layers between models to see where the math went |

**Choosing and copying units**

| Script | Job |
|---|---|
| `search_1p4b.py` | The original 1.4B search |
| `sparse_mlp_switches.py` | The same search with more settings, used by the later runs |
| `matched_lowmem.py`, `sparse_lowmem.py` | The first two 2.7B searches, in a version that uses less memory |
| `search_2p7b.py` | The later 2.7B searches |
| `match_random_1p4b.py` | Draws the matched random units |
| `matched_controls.py` | Tests different numbers of units, and holds shared helpers |
| `frozen_controls.py` | The first set of comparison edits at 1.4B |
| `extra_controls.py`, `magnitude_control.py` | Simpler ways to choose units: by weight change, activation change or activation |
| `build_edits.py`, `build_mix.py`, `average_checked.py` | Write the edited, mixed and averaged models |

**Scoring**

| Script | Job |
|---|---|
| `run_1p4b.py`, `measure.py`, `evaluate.py` | Score edits on the math tests; `evaluate.py` also runs the long-input tests |
| `run_polaris.py`, `score_tabmwp_2p7b.py` | Score the 2.7B edits on GSM8K and TabMWP; `run_polaris.py` also runs the 1.4B long-input tests |
| `tab_sensitivity.py` | Rescores TabMWP counting only answers that say "The answer is" |
| `transfer_short.py`, `transfer_short_avg.py` | SVAMP and arithmetic tests |
| `transfer_long.py`, `transfer_long_avg.py` | Long-input tests |
| `tradeoff_main.py`, `broad_eval.py` | Early long-input and general-knowledge checks |
| `freeze.py` | Picks the 1,000 TabMWP questions and saves the inputs for the follow-up runs |

`plans/` holds the settings we wrote down before the follow-up runs.

## Before you rerun the follow-ups

Only `search_1p4b.py`, `eval_gsm8k_vllm.py`, `swap_stage3.py` and `tradeoff_main.py` are meant to run on their own. The others expect files from our machines, so you'll need to change paths. The 2.7B searches also need `flash-linear-attention==0.6.1` and `fla-core==0.6.1`. We haven't tested this folder from a fresh install.
