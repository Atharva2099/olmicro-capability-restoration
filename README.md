# What does a language model lose when you keep training it?

Last updated: 2026-12-23

**Paper:** [Benchmark Recovery after Continued Training: Selective Weight Restoration in Olmicro](paper/olmicro.pdf)

Olmicro is a family of small open language models. Its developers trained it in stages, and the last stage taught it to read much longer inputs. After that stage, its math was worse: the 1.4B model went from solving 783 grade-school problems to 655, out of 1,319.

Going back to the earlier model would bring the math back, but lose the long inputs. So we tried copying back only a small part of it.

![Colored grids showing one in five units copied from the earlier model into the final model](figures/idea.png)

Each square stands for many *units*, the small parts that make up a layer. We copy one in five from the first four layers and leave everything else alone. A short search picks which ones, using 30 worked math problems.

## Most of the math came back

![Bar chart of math accuracy for the earlier model, final model, random units and chosen units](figures/recovery.png)

Which units you copy matters. Copying the same number of random ones barely helped, even when they came from the same layers and had changed by similar amounts.

<sub>GSM8K math problems. Chosen units are the average of five searches. Random units are the average of ten draws.</sub>

## But some new answers were lost

![Bars showing 68 percent of lost answers returned and 46 percent of new answers survived with chosen units](figures/exchange.png)

The final model had also learned to solve 106 problems that the earlier one couldn't. Our edit brought back about two thirds of the lost answers, but kept fewer than half of the new ones.

A single score hides this. Two models can get the same total while solving different problems.

<sub>1.4B model, GSM8K.</sub>

## Why not just average the two models?

![Math accuracy against long-input retrieval for whole-model mixes and for chosen units](figures/mixing.png)

We tried that too. Each blue dot mixes the two whole models, labeled with the earlier model's share. Up and to the right is better.

Adding more of the earlier model helped math, but the mix soon stopped finding codes hidden in long inputs. Copying chosen units brought back most of the math and still found most of the codes. If you only care about math, averaging is simpler, and it did about as well on the 2.7B model.

<sub>The 1.4B scores here come from a different GPU than the charts above, so they differ slightly.</sub>

## What to keep in mind

- We tested one model family, at two sizes.
- GSM8K helped us choose which layers to edit. On TabMWP, a second math test we scored after fixing the first edits, chosen units still beat random ones by about 6 points at both sizes.
- Long inputs weren't fully protected. On the 2.7B model, the edits found 80% of codes in 62,000-token inputs, against 98% for the final model. They were also worse at tracking variables through long math text.
- The averaging mixes used fixed shares, while our edits were learned. A smarter mix might do better.

## Check the numbers

No GPU needed. This recalculates the paper's main results from the saved answers:

```bash
uv run --no-project --with numpy python reproduce.py
```

## Where things are

| Folder | What's in it |
|---|---|
| [`paper/`](paper) | The paper and its LaTeX source |
| [`results/`](results) | Every scored answer, and the units we copied |
| [`experiments/`](experiments) | The code that ran on GPUs |
| [`figures/`](figures) | The charts on this page and the script that draws them |

Built on [Olmicro](https://github.com/allenai/olmicro) from the Allen Institute for AI. Related work is cited in the paper.

Code and results are under the [MIT license](LICENSE). The paper and the TeX Gyre Heros fonts in `paper/` are not covered by it.
