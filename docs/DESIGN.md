# Design notes

## Stages
`data → pretrain → sft → pairs → dpo → eval → extras → ablation → plots`

| stage | what happens |
|---|---|
| data | train the BPE tokenizer, write token files |
| pretrain | 4000 steps, about 524M tokens |
| sft | (instruction, story) pairs from TinyStoriesInstruct; only the story is scored |
| pairs | 6 samples per prompt; best and worst by rubric become chosen and rejected |
| dpo | 300 steps against a frozen copy of the SFT model |
| eval | SFT vs DPO on held-out prompts |
| extras | SFT without pretraining, and DPO with beta 0.5 |
| ablation | one variant per design choice |
| plots | loss curves and ablation figures |

Run a subset with `scripts/run_pipeline.py --stages ablation plots`.

## Ablation
Each variant changes one thing from the baseline. All use a 21M-parameter model,
1000 steps (about 65M tokens). The baseline and the five closest variants are
run with seeds 0, 1 and 2 (`notebooks/ablation_seeds.py`); the rest use seed 0. Variants: LayerNorm, GELU,
learned positions, post-norm, untied weights, no warmup, constant LR, no weight
decay, no gradient clipping, and a 2048-token vocabulary.

- The metric is validation **bits per byte**, which stays comparable when the
  vocabulary changes.
- With one seed, small differences can be noise.
- Short runs favour choices that learn fast.
- A variant that diverges is still a result; check its `log.csv`.

## What DPO measures
There are no human labels. "Preferred" means a higher rule-based score: uses the
required words, includes dialogue when asked, repeats itself less, and finishes
its last sentence. DPO is trained and evaluated on this rubric (on different
prompts), so the claim it supports is "DPO improves the rubric", not "DPO writes
better stories".
