# Olmicro Capability Restoration
Last updated: 2026-12-21

Experiments investigating whether mathematical performance lost
during long-context training can be recovered by selectively
restoring weights from an earlier checkpoint.

## Experimental setup

The experiments use `allenai/olmicro-1.4b-base` at three stages:

| Checkpoint | Revision |
|---|---|
| End of Stage 2 | stage2-step0011921 |
| Early Stage 3 | stage3-step0005000 |
| Final checkpoint | main |

Stage 3 extends the context window from 8,192 to 65,536 tokens.

The investigation starts with checkpoint evaluation and whole-layer
transplants, then narrows the intervention to individual MLP neurons
in layers 0–3.

## Installation

Requires Linux, Python 3.12 and a CUDA-capable GPU with bfloat16
support. Long-context evaluations require additional GPU memory.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

Model checkpoints and public datasets are downloaded on demand.

## Checkpoint evaluation

Evaluate GSM8K accuracy across checkpoints.

```bash
uv run --no-project python eval_gsm8k_vllm.py --smoke
```

Run the checkpoint evaluation:

```bash
uv run --no-project python eval_gsm8k_vllm.py --part both
```

The evaluation uses an eight-example prompt and reports greedy
and sampled accuracy.

## Layer transplantation

Compare groups of layers by transplanting weights between
checkpoints in both directions.

```bash
uv run --no-project python swap_stage3.py --depth
uv run --no-project python swap_stage3.py --depth2 \
  --out outputs/depth2.json
uv run --no-project python swap_stage3.py --depth3 \
  --out outputs/depth3.json
```

## Neuron selection

The first four MLP layers contain 40,960 candidate neurons.
Each candidate receives a continuous switch between its earlier
and final contributions. Model weights remain frozen during search.

The search objective combines:

- KL divergence from Stage 2 predictions on worked math solutions.
- KL divergence from final checkpoint predictions on passkey
  retrieval prompts, weighted by 0.5.

The switches are ranked after optimisation. For selected neurons,
the gate and up-projection rows and down-projection columns are
copied from Stage 2 into the final checkpoint.

The resulting model requires no additional inference parameters.

### Smoke test

```bash
uv run --no-project python sparse_mlp_switches.py \
  --mode search --smoke --masks outputs/smoke_masks.json

uv run --no-project python sparse_mlp_switches.py \
  --mode eval --smoke --masks outputs/smoke_masks.json
```

### KL selection

```bash
uv run --no-project python sparse_mlp_switches.py \
  --mode search --target s2 \
  --n_math 30 --n_niah 3 --steps 40 \
  --seed 42 --math_offset 0 \
  --masks outputs/olmicro14b_sparse_mlp_masks.json
```

Second selection:

```bash
uv run --no-project python sparse_mlp_switches.py \
  --mode search --target s2 \
  --n_math 30 --n_niah 3 --steps 40 \
  --seed 7 --math_offset 30 \
  --masks outputs/olmicro14b_sparse_mlp_masks_seed2.json
```

### Gold objective

Replace the mathematical KL objective with cross-entropy on
the recorded next tokens in the worked solutions.

```bash
uv run --no-project python sparse_mlp_switches.py \
  --mode search --target gold \
  --n_math 30 --n_niah 3 --steps 40 \
  --seed 42 --math_offset 0 \
  --masks outputs/gold_masks.json
```

### Evaluate selected neurons

```bash
uv run --no-project python sparse_mlp_switches.py \
  --mode eval --n_gsm 1319 --trials 0 \
  --conds graft_20pct \
  --masks outputs/olmicro14b_sparse_mlp_masks.json \
  --out outputs/kl_eval.json
```

Use distinct output filenames when evaluating different masks.

## Long-context evaluation

```bash
uv run --no-project python tradeoff_main.py --smoke
uv run --no-project python broad_eval.py --smoke
```

`broad_eval.py` requires both KL selection files. It evaluates
passkey retrieval, variable tracking, MMLU, ARC-Challenge and
HellaSwag.

## Repository contents

| Script | Purpose |
|---|---|
| eval_gsm8k_vllm.py | GSM8K checkpoint evaluation |
| swap_stage3.py | Layer and component transplantation |
| sparse_mlp_switches.py | Neuron selection and grafting |
| tradeoff_main.py | Math and retrieval evaluation |
| broad_eval.py | Cross-task evaluation |

## Reproducibility

This repository contains the original 1.4B experimental
implementation. It does not include the subsequent 2.7B
replication, matched multi-seed controls, restoration curves
or all transfer experiments.

The dependency specification is not a frozen snapshot of the
original training environment. Exact numerical reproduction
may depend on model revisions, inference settings and library
versions.

The experiments are exploratory. GSM8K test results informed
the choice of layers investigated.

## References

- [Olmicro](https://github.com/allenai/olmicro)
- [Chantless](https://github.com/DeusExperiments/chantless)
- [GSM8K](https://github.com/openai/grade-school-math)
- [Task-Specific Skill Localization](https://arxiv.org/abs/2302.06600)
- [Localize-and-Stitch](https://arxiv.org/abs/2408.13656)
- [LongReD](https://arxiv.org/abs/2502.07365)
