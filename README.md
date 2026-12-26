# minillm: a small LLM from scratch

Tokenizer, data pipeline, transformer, training loop, instruction tuning and DPO
in plain PyTorch. The main model has 36M parameters and trains on
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) with
Kaggle's free GPUs.

**Try it:** [live demo](https://huggingface.co/spaces/vasistasaimagam/minillm-demo) · [model weights](https://huggingface.co/vasistasaimagam/minillm)

## Results

| Model | Rubric score (max 7) |
|---|---|
| SFT from scratch | 4.93 |
| SFT on the pretrained model | 6.14 |
| After DPO | 6.89 |

Pretraining reached a validation loss of 1.171 (0.4145 bits per byte). The score
checks rules such as using the requested words, not whether a story makes sense.
See the [full report](docs/REPORT.md) for the ablations, sample stories and
limitations.

![Ablation curves](results/ablation_curves.png)

## Layout

```
minillm/              the library
  tokenizer.py        byte-level BPE, trained from scratch
  config.py           config files and --set overrides
  data/
    pretrain.py       download, tokenize to uint16 files, deterministic batches
    instruct.py       chat format, padding, (prompt, response) files
  model/
    transformer.py    RMSNorm, SwiGLU, RoPE, pre-norm, tied weights (all switchable)
    generate.py       batched sampling with a KV cache
  training/
    engine.py         AdamW, warmup + cosine, AMP, DDP, checkpoint/resume
    losses.py         language-model and DPO losses
  evaluation/
    rubric.py         rule-based quality checks
    sampling.py       sample replies and score them
scripts/              one command per stage; run_pipeline.py runs them all
configs/              base.json (real run), tiny.json (smoke test)
notebooks/            kaggle.ipynb, ablation_seeds.py
demo/                 Gradio app and model card for Hugging Face
tests/                unit tests, one file per part
docs/                 report, design notes, Kaggle guide
results/              tables, plots and training logs from the Kaggle run
```

`data/` and `runs/` are created when you run it. They are not in the repository,
so trained weights are kept on
[Hugging Face](https://huggingface.co/vasistasaimagam/minillm).

## Docs

| file | contents |
|---|---|
| [REPORT.md](docs/REPORT.md) | results, ablations, samples, limitations |
| [DESIGN.md](docs/DESIGN.md) | stages, ablation design, what DPO measures |
| [KAGGLE.md](docs/KAGGLE.md) | how to run and resume on Kaggle |

## Run locally

```bash
pip install -r requirements.txt
python -m pytest -q tests
python scripts/run_pipeline.py --config configs/tiny.json   # downloads TinyStories
python scripts/chat.py --model runs/dpo/final.pt --words "dog,ball,happy"
```

`chat.py` reads the tokenizer from `data/base/`; after a tiny run add
`--tokenizer data/tiny/tokenizer.json`.

Any config value can be overridden: `--set model.norm=layer train.lr=3e-4`.

## License

The code is under the [MIT License](LICENSE).

## Data license

TinyStories is published under CDLA-Sharing-1.0.
