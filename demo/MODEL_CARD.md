---
language: en
pipeline_tag: text-generation
datasets:
  - roneneldan/TinyStories
  - roneneldan/TinyStoriesInstruct
---

# minillm: a 36M-parameter story model built from scratch

A byte-level BPE tokenizer and a decoder-only transformer (width 512, 10 layers,
8 heads, context 512, vocabulary 8192) written in plain PyTorch, pretrained on
TinyStories, instruction-tuned on TinyStoriesInstruct and then tuned with DPO.

Code, training logs and full report:
https://github.com/tobi6903/Minillm-From-Scratch

These files are **not** loadable with `transformers`. Use the code above.

| file | contents |
|---|---|
| `pretrain.pt` | pretrained model (524M tokens) |
| `sft.pt` | after instruction tuning |
| `dpo.pt` | after DPO (beta 0.1) |
| `tokenizer.json` | the tokenizer |

## Use

```bash
git clone https://github.com/tobi6903/Minillm-From-Scratch
cd Minillm-From-Scratch
pip install -r requirements.txt huggingface_hub
hf download __MODEL_REPO__ --local-dir weights
python scripts/chat.py --model weights/dpo.pt --tokenizer weights/tokenizer.json --words "rabbit,moon,kind"
```

## Results

| model | rubric score (max 7) |
|---|---|
| SFT | 6.14 |
| DPO | 6.89 |

Pretraining reached 0.4145 validation bits per byte.

## Limitations

- It only writes simple children's stories, and many do not make sense.
- DPO preferences came from a rule-based score, not people, and the same rules
  were used to evaluate. A higher score does not mean a better story.

## Data license

TinyStories is published under CDLA-Sharing-1.0.
