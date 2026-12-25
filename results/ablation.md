| variant | params (M) | val bits/byte | vs baseline | seeds |
|---|---|---|---|---|
| baseline | 20.8 | 0.5602 | +0.0000 | 1 |
| no_weight_decay | 20.8 | 0.5610 | +0.0008 | 1 |
| layernorm | 20.9 | 0.5612 | +0.0010 | 1 |
| constant_lr | 20.8 | 0.5627 | +0.0025 | 1 |
| no_grad_clip | 20.8 | 0.5636 | +0.0034 | 1 |
| untied_weights | 24.0 | 0.5651 | +0.0050 | 1 |
| vocab_2048 | 18.5 | 0.5802 | +0.0200 | 1 |
| learned_pos | 21.0 | 0.5812 | +0.0210 | 1 |
| gelu_ffn | 20.8 | 0.5947 | +0.0345 | 1 |
| no_warmup | 20.8 | 0.6169 | +0.0568 | 1 |
| post_norm | 20.8 | 2.0632 | +1.5030 | 1 |

Lower is better. With one seed, treat small differences as noise.
