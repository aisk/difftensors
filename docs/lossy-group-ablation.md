# Lossy group ablation (SDXL)

Question: do some parts of an SDXL checkpoint tolerate lossy quantization better
than others, so that a per-group `S` could shrink diffs further at the same image
quality?

Answer: not in a way this benchmark can show. The default stays one global `S`.

## Setup

- Base Illustrious-XL v0.1, target Perfect Illustrious XL v8 (same pair as the README).
- `bench/ablate_groups.py`: for each group, only that group's tensors are quantized
  at `S = 1.0` (mode `only`); everything else is kept exact. Each checkpoint is
  rendered with the 8 prompts x 2 seeds of `bench/render_eval.py` and compared with
  renders of the exact target.
- The VAE is identical in base and target, so it has no variant.

## Results

| group | saved at S=1 | image MSE | PSNR dB |
|---|---|---|---|
| all | 3580 MiB | 1026 | 18.0 |
| unet | 2962 MiB | 1074 | 17.8 |
| unet out2 (low-res output blocks) | 1397 MiB | 839 | 18.9 |
| unet ff | 1447 MiB | 760 | 19.3 |
| unet attn1 | 476 MiB | 640 | 20.1 |
| unet out1 | 125 MiB | 535 | 20.9 |
| unet res_skip | 16 MiB | 526 | 20.9 |
| unet in2 | 874 MiB | 428 | 21.8 |
| unet attn2 (to_k/to_v, to_q/to_out) | 365 + 229 MiB | 338 / 319 | 22.8 / 23.1 |
| unet io (conv_in, conv_out) | ~0 MiB | 307 | 23.3 |
| unet mid | 469 MiB | 253 | 24.1 |
| te2 / te1 | 514 / 104 MiB | 217 / 197 | 24.8 / 25.2 |
| unet emb | 8 MiB | 188 | 25.4 |

## Why the result is weak

- Rendering is deterministic (two identical variants gave identical MSE), but any
  change to the weights moves the sampling trajectory. Quantizing two tiny conv
  tensors (`io`, ~0 MiB) already costs 23.3 dB, about the same as the whole model
  at the default `S = 0.25` (23.8 dB in the README). Image MSE has a floor of
  roughly 190-300 for any perturbation.
- Below that floor groups cannot be told apart, so per-byte sensitivity is
  dominated by the floor, and per-group MSEs do not add up (sum of te1 + te2 +
  unet: 1488, all: 1026). 8x-downsampled MSE ranks the groups the same way.

## What it does suggest

- Most sensitive: UNet low-resolution output blocks (out2), feed-forward (ff),
  self-attention (attn1). These are also the largest groups.
- Least sensitive: text encoders, UNet mid block, cross-attention.
- Moving te1, te2, mid and attn2 from `S = 0.25` to `S = 1` would save about
  350 MiB (1.70 -> ~1.36 GiB, ~20%). Raising the global `S` to 0.5 already saves
  15%, and this benchmark cannot show the per-group version looks better.

## If this is picked up again

- Use a metric with a lower floor than final-image MSE: e.g. LPIPS, or the
  difference in predicted noise / latents after a few steps from the same input.
- `--mode except` (keep one group exact, quantize the rest) measures what each
  group buys back from the all-quantized model, which is less affected by the floor.
- A per-group `S` needs name-based rules for each architecture, which the library
  does not have today.

Reproduce: see the docstring of `bench/ablate_groups.py`
(`groups`, `sizes`, `run --s 1.0`, `report`).
