# Results

Last updated: 2026-12-23

One file per test, model size and GPU. Compare scores within a file, because the same model can score slightly differently on another GPU.

| Name in the files | Meaning |
|---|---|
| `earlier`, `final` | The two released models |
| `A` to `E` | Our five edits |
| `random_101`, `random_201`, ... | Matched random edits |
| `random_unmatched` | A plain random draw, in the SVAMP and arithmetic files only |
| `no_penalty_A`, `no_penalty_B` | Edits A and B, searched without the long-input penalty |
| `mix_10` to `mix_50` | Whole-model mixes, with the earlier model's share in percent |
| `average` | The 50% mix, in the L4 files |

**Math files** (`gsm8k`, `tabmwp`, `svamp`, `arith`)
- `correct`: one digit per question, 1 for right and 0 for wrong, in the order of `question_ids`
- `prediction`: the number taken from the model's answer
- `explicit`: 1 if the model wrote "The answer is" (GSM8K and TabMWP only)

**Long-input files** (`long`)
- `scores`: one score per prompt
- `names_listed`: how many variable names the model gave, for the tracking test
- `prompt_sha256`: a fingerprint of each prompt

**Unit files** (`units`): the units copied from the earlier model, listed by layer.

Full generated text, model weights and benchmark questions aren't included. TabMWP comes from [PromptPG](https://github.com/lupantech/PromptPG).