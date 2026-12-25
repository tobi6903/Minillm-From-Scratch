# A 36M-parameter language model from scratch

## Summary
I built a byte-level BPE tokenizer, data pipeline, decoder-only transformer and
training loop, pretrained a 36.3M-parameter model on TinyStories, then tuned it
to follow instructions (SFT) and applied DPO. On 500 held-out prompts, the
rule-based score rose from 4.93 (SFT from scratch) to 6.14 (SFT on the
pretrained model) to 6.89 (after DPO).

## Setup
- Hardware: Kaggle, 2 x T4
- Parameters: 36.3M (vocabulary 8192, width 512, 10 layers, 8 heads, context 512)
- Pretraining tokens seen: 524M (4000 steps)
- Training time: pretraining about 2.3 h; the whole pipeline about 6.5 h

## Pretraining
![loss](../results/loss_pretrain.png)

Final validation loss: 1.171. Bits per byte: 0.4145.

## Ablation
![curves](../results/ablation_curves.png)
![delta](../results/ablation_delta.png)

Each run is a smaller model (width 384) trained for 1000 steps (about 65M
tokens), changing one thing from the baseline. Metric: validation bits per byte,
lower is better. The baseline and the five closest variants ran with 3 seeds
(mean ± standard deviation); the rest ran once.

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

The curve plot shows seed 0 of each variant.

- **Post-norm failed to train** in this setup: its loss stayed at about 2.06
  bits per byte from the first evaluation (step 100) to step 1000. I have not
  tested why, or whether a lower learning rate would fix it.
- **Warmup mattered most** among the training settings (+0.056 without it).
- **SwiGLU beat GELU** (+0.034 for GELU) at about the same parameter count.
- **RoPE beat learned positions** (+0.020).
- **A 2048 vocabulary was worse** (+0.019). Bits per byte is comparable across
  tokenizers. Its run saw the same number of tokens, so less text.
- **Tied weights, gradient clipping and LR decay each helped slightly.** Removing
  any one of them was worse than the baseline with the same seed in all 3 seeds:
  untied weights by 0.005 to 0.007 (despite 3.2M more parameters), no clipping
  by 0.003 to 0.009, constant LR by 0.002 to 0.004.
- **LayerNorm and no weight decay showed no clear difference.** Both were within
  0.001 of the baseline in every seed. This may change with longer training.

## Instruction tuning
![loss](../results/loss_sft.png)

2000 steps, 51.6M response tokens. Pretrained model: final validation loss
1.150. From scratch: 2.012. The loss is computed on the response only.

## DPO
![loss](../results/loss_dpo.png)

4147 preference pairs kept from 6000 prompts; 300 steps. Training loss fell
from 0.693 to 0.040 (beta 0.1).

| model | words | dialogue | unique | ended | score | length |
|---|---|---|---|---|---|---|
| SFT from scratch | 0.373 | 0.944 | 0.968 | 0.928 | 4.925 | 206.5 |
| SFT | 0.771 | 0.982 | 0.960 | 0.924 | 6.140 | 211.1 |
| DPO, beta 0.1 | 0.993 | 1.000 | 0.979 | 0.956 | 6.894 | 229.5 |
| DPO, beta 0.5 | 0.949 | 0.992 | 0.972 | 0.976 | 6.757 | 207.6 |

Beta 0.1 scored highest but wrote stories about 9% longer than SFT. Beta 0.5
kept most of the gain with no increase in length.

### Samples

Both are unedited model output from `results/eval.md`.

**Where DPO helped.** Words asked for: hear, oven, foolish. SFT never uses "foolish"; DPO uses all three.

SFT:

> Once upon a time there was a little girl named Emily. She loved to play in the backyard. One day she heard a noise outside. It was a strange sound; it sounded like something was making.
>
> Emily ran to the window and saw that it was an old oven in the backyard. She had never seen it before.
>
> Emily asked her mom, "What's that, Mommy?"
>
> Her mom replied, "It's a oven. We use it to bake cookies."
>
> Emily was excited to hear this and asked her mom, "What's inside the oven?"
>
> "It's a kitchen," her mom said. "It's a secret place where we cook cookies when we're not here."
>
> Emily couldn't wait to try one. She quickly finished baking the cookies and ran to the oven. She was so excited to explore the inside that she forgot to come home from school.
>
> The moral of the story is that good things can happen when you share with others. Even the wisest of treats in life can get inside of you.
>
> Summary: A little girl named Emily discovers a secret oven in her backyard and wants to open it. Her mom calls her friends and they discover it's a little girl named Emily's baking skills. Emily learns the importance of sharing what you have with others.

DPO:

> Once upon a time, there was a foolish oven. The oven would always hear the delicious baking sounds inside it. One day, a little girl named Lily heard the oven talk. "Hello little girl, would you like to hear me?" she asked.
>
> "Yes, please!" said the oven. "I'm really hot." Lily didn't understand what that meant, so she asked her mommy. "It means the oven makes our food warm and ready to cook," her mommy explained.
>
> Later that day, Lily and the oven talked about fun things like baking cakes and baking cookies. Lily told the oven, "I'm sorry you didn't answer. I have one more oven and it's really important."
>
> The oven was amazed and said, "You're so foolish, Lily. But you're right. Let's learn from each other!"
>
> From that day on, Lily and the oven became the best of friends. They learned that when they were wise, they could make amazing things happen.
>
> Summary: Lily's story of helping the oven learn how to be a little foolish and make delicious food, which they become best friends and learn from each other.

**Where it did not.** Words asked for: spray, beef, nice. Both use all three, but the DPO story makes less sense ("Bessie's beef was very beef").

SFT:

> One day, a nice cat named Tom went to play outside. He found some beef in the grass. Tom thought it looked yummy, so he ate it all up.
>
> Tom's friend, a dog named Max, came to play too. Max saw the beef and said, "Wow, this beef smells good!" Tom wagged his tail and said, "Yes, it's a nice sauce for our eat."
>
> Suddenly, a spray of oil came out of the road. It made a big mess on the ground. Tom said, "This is why the oil smells bad. I don't know what to do!" Max said, "Let's clean it up and wash it away." So, they did, and the oil went away.
>
> After they cleaned up, the oil was gone, and the sun was shining. Tom and Max were happy they cleaned up the oil. They played together all day, and they learned that they could have fun, even when things got a little dirty.
>
> Summary: Tom the cat and Max the dog find a spray of oil and have fun cleaning up it, but they clean it up so it don't look bad anymore.

DPO:

> Once upon a time, there was a nice cow named Bessie. Bessie lived on a farm with many other animals. They all loved to play together.
>
> One day, Bessie's beef was very beef. It was very nice and made Bessie happy. She sprayed some on her face to cool down. But then, something strange happened. The smell was very tasty, and Bessie started to feel funny.
>
> Bessie realized she was spraying some food with her nose! She thought it was funny, so she sprayed some food to give her friends some of the yummy food. All the other animals laughed and clapped.
>
> From that day on, Bessie and her friends called her nice and useful. They loved to spray and eat beef, but they knew that was the best way to live on their farm.
>
> Summary: Bessie, a cow, befriends her cow friends and spray some food to feel good, which makes her friends cheer up and give her a special snack.

## How it was measured
- Validation loss uses a fixed sample of 50 batches from text not used in
  training, so it is an estimate rather than the full validation set.
- Bits per byte = loss / ln 2 / bytes per token, which allows comparing
  tokenizers.
- Story scores use 500 held-out prompts and the same sampling seed for every
  model. The score has a maximum of 7 and is applied to the whole reply,
  including the closing "Summary:" line if the model writes one.

## Limitations
- Preferences come from a rule-based score, not people, and the same rubric is
  used to evaluate. The DPO gain shows the model learned the rubric, not that
  people would prefer its stories.
- The rubric does not measure whether a story makes sense, and many stories from
  both SFT and DPO do not.
- Three seeds is a small sample, and five variants ran only once.
- The ablations are short runs on a smaller model.
- The model only knows simple stories.

## What I would try next
- Rerun post-norm with a lower learning rate.
- Judge SFT and DPO stories with people or a separate model.
