| variant | params (M) | val bits/byte | vs baseline | seeds |
|---|---|---|---|---|
| baseline | 20.8 | 0.5612 ± 0.0018 | +0.0000 | 3 |
| layernorm | 20.9 | 0.5614 ± 0.0010 | +0.0001 | 3 |
| no_weight_decay | 20.8 | 0.5617 ± 0.0014 | +0.0005 | 3 |
| constant_lr | 20.8 | 0.5640 ± 0.0015 | +0.0028 | 3 |
| untied_weights | 24.0 | 0.5668 ± 0.0016 | +0.0056 | 3 |
| no_grad_clip | 20.8 | 0.5675 ± 0.0044 | +0.0062 | 3 |
| vocab_2048 | 18.5 | 0.5802 | +0.0189 | 1 |
| learned_pos | 21.0 | 0.5812 | +0.0200 | 1 |
| gelu_ffn | 20.8 | 0.5947 | +0.0335 | 1 |
| no_warmup | 20.8 | 0.6169 | +0.0557 | 1 |
| post_norm | 20.8 | 2.0632 | +1.5020 | 1 |

Lower is better. With one seed, treat small differences as noise.
