# difftensors

Lossless diffs between safetensors files (e.g. an SDXL fine-tune against its base model),
with a loading API that restores them on the fly.

## CLI

```sh
difftensors diff base.safetensors finetuned.safetensors   # -> finetuned.difftensors
difftensors apply finetuned.difftensors                   # -> finetuned.safetensors
difftensors chain finetuned.difftensors                   # show base chain
```

`-s/--search-path DIR` adds directories to search for parent models; `apply -b BASE` skips the search.

## Python

```python
import difftensors

difftensors.create_diff("base.safetensors", "finetuned.safetensors")
difftensors.apply_diff("finetuned.difftensors")

# Drop-in for safetensors loading (needs `difftensors[torch]` for framework="pt")
sd = difftensors.load_file("finetuned.difftensors", device="cpu")
with difftensors.safe_open("finetuned.difftensors", framework="pt") as f:
    print(f.chain, f.metadata())
    t = f.get_tensor("model.diffusion_model.out.2.weight")
```

Plain `.safetensors` files pass through the same API unchanged.

## Parents and chains

A diff records its parent by the sha256 of the whole parent file (the hash Civitai shows)
and by the sha256 of every tensor it takes from the parent. A parent may itself be a
`.difftensors` file, so diffs form a tree of any depth.

Parents are looked up in this order, and the first match wins:

1. a file with the recorded parent name, in the diff's directory or a search path
2. any `.safetensors` / `.difftensors` file in the diff's directory
3. any such file under the search paths (`search_paths=`, `-s`, or `DIFFTENSORS_PATH`)

A candidate matches if its file sha256 equals the recorded one, or, as a fallback, if every
tensor the diff needs has the recorded hash (e.g. the base was re-saved with different
metadata). Either way the restored file is byte-identical to the original target.

Hashes of `.safetensors` files are cached in `~/.cache/difftensors/hashes.json`
(override with `DIFFTENSORS_CACHE`), keyed by path, size and mtime.

## Lossy mode (experimental)

```sh
difftensors diff base.safetensors finetuned.safetensors --lossy        # S = 0.25
difftensors diff base.safetensors finetuned.safetensors --lossy 0.5
```

`--lossy S` (`create_diff(..., lossy=S)`) quantizes the fine-tune delta `target - parent`
of each changed tensor uniformly, with step `S × rms(delta)` per tensor
(`--lossy-ref weight`: `S × rms(parent)`), and entropy-codes the integer steps
(int8, or int16 if needed) with zstd. Smaller `S` means a larger, more accurate file.
A bare `--lossy` uses `S = 0.25` (`DEFAULT_LOSSY`), chosen from the measurements below.

The restored file is not identical to the original target, but it is deterministic:
the reconstruction uses only element-wise float operations, so every restore gives the
same bytes, and they are verified against the recorded sha256 like any other diff. The
index records the settings and the sha256 of the original file. `diff` reports the
relative RMS error of the delta (`delta error`, 1.0 means reverting to the parent) and of
the weights, plus the worst tensor.

A diff created on top of a lossy diff (or of a file restored from one) is relative to the
lossy reconstruction, not to the original target.

Only F16 and F32 tensors with at least 2 dimensions and 4096 elements, finite values,
and the same name, dtype and shape as in the parent are quantized. Everything else
(BF16, biases and norms, small tensors, new tensors) stays lossless.

### What to expect

Measured on Illustrious-XL v0.1 → Perfect Illustrious XL v8, a heavy community full
fine-tune that changes nearly every UNet weight (6.46 GiB fp16). "Delta error" is
`‖restored − target‖ / ‖target − parent‖` (100% = the parent model). PSNR compares
16 renders (8 prompts × 2 seeds, 1024², Euler, 28 steps, CFG 6, ComfyUI) against the
same renders from the original model; renders of the original are bit-reproducible, so
every difference comes from the weights. Diffusion amplifies small weight changes into
small detail changes, so PSNR is modest even when images look the same at a glance.

| option | diff size | of original | delta error | PSNR | perceived |
|---|---|---|---|---|---|
| lossless (default) | 4.55 GiB | 70.4% | 0 | identical | bit-identical model |
| `--lossy 0.125` | 2.00 GiB | 30.9% | 3.6% | 25.6 dB | indistinguishable unless compared side by side |
| `--lossy 0.25` | 1.70 GiB | 26.3% | 7.2% | 23.8 dB | same composition and style, tiny detail changes |
| `--lossy 0.5` | 1.44 GiB | 22.4% | 14.4% | 21.5 dB | same composition and style, small details differ |
| `--lossy 1.0` | 1.06 GiB | 16.3% | 28.9% | 19.3 dB | same composition and style, details (background figures, accessories, hair length) differ |
| `--lossy 2.0` | 0.73 GiB | 11.2% | 57.4% | 14.4 dB | degraded: grainy textures, color shifts — not recommended |
| `--lossy 4.0` | 0.25 GiB | 3.9% | 91.9% | 11.9 dB | broken |
| LoRA rank 128 (for comparison) | 0.95 GiB | — | 79.2% | 12.0 dB | different images; further from the original than the parent |
| parent model | — | — | 100% | 13.0 dB | |

For reference, compressing the fine-tuned model on its own (no diff) gives 82.7%.

`--lossy 0.25` to `1.0` is the useful range. A LoRA extracted from a full fine-tune like
this one is not a substitute: the delta is close to full rank (rank 128 keeps only ~37% of
its energy) and the result drifts away from both models.

![lossy comparison, cafe scene](docs/images/lossy_cafe.jpg)
![lossy comparison, mecha](docs/images/lossy_mecha.jpg)

All 8 test prompts (first seed), downscaled to 256²; the `S` columns are `--lossy S`:

| prompt | original | `0.125` | `0.25` (default) | `0.5` | `1.0` | `2.0` | LoRA r128 | parent |
|---|---|---|---|---|---|---|---|---|
| face close-up | <img src="docs/images/renders/0_original.jpg" width="128"> | <img src="docs/images/renders/0_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/0_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/0_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/0_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/0_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/0_lora-r128.jpg" width="128"> | <img src="docs/images/renders/0_parent.jpg" width="128"> |
| full body, hands | <img src="docs/images/renders/1_original.jpg" width="128"> | <img src="docs/images/renders/1_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/1_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/1_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/1_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/1_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/1_lora-r128.jpg" width="128"> | <img src="docs/images/renders/1_parent.jpg" width="128"> |
| scenery | <img src="docs/images/renders/2_original.jpg" width="128"> | <img src="docs/images/renders/2_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/2_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/2_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/2_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/2_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/2_lora-r128.jpg" width="128"> | <img src="docs/images/renders/2_parent.jpg" width="128"> |
| three girls, cafe | <img src="docs/images/renders/3_original.jpg" width="128"> | <img src="docs/images/renders/3_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/3_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/3_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/3_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/3_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/3_lora-r128.jpg" width="128"> | <img src="docs/images/renders/3_parent.jpg" width="128"> |
| mecha | <img src="docs/images/renders/4_original.jpg" width="128"> | <img src="docs/images/renders/4_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/4_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/4_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/4_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/4_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/4_lora-r128.jpg" width="128"> | <img src="docs/images/renders/4_parent.jpg" width="128"> |
| patterned clothes | <img src="docs/images/renders/5_original.jpg" width="128"> | <img src="docs/images/renders/5_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/5_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/5_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/5_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/5_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/5_lora-r128.jpg" width="128"> | <img src="docs/images/renders/5_parent.jpg" width="128"> |
| low-key lighting | <img src="docs/images/renders/6_original.jpg" width="128"> | <img src="docs/images/renders/6_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/6_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/6_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/6_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/6_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/6_lora-r128.jpg" width="128"> | <img src="docs/images/renders/6_parent.jpg" width="128"> |
| flat color | <img src="docs/images/renders/7_original.jpg" width="128"> | <img src="docs/images/renders/7_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/7_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/7_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/7_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/7_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/7_lora-r128.jpg" width="128"> | <img src="docs/images/renders/7_parent.jpg" width="128"> |

`--lossy-ref weight` (step relative to the parent weights) lands on the same
size/quality curve: slightly better at large sizes, but at small sizes it drops the
whole delta of some tensors, so `delta` is the default.

## Format

Tensors with the same name, dtype and shape as in the parent are stored as the
element-wise integer difference of their bit patterns, read as a signed integer of the
same width and zigzag-encoded (0, -1, 1, -2, … → 0, 1, 2, 3, …) so that small changes of
either sign have zero high bytes; identical tensors are stored as a marker only; others
are stored as-is. Lossy "quant" tensors store the zigzag-encoded quantized delta and the
step. Payloads are byte-shuffled
and compressed with zstd (`compression.zstd`), one frame per tensor, using parallel
threads. A JSON index at the end of the file holds the parent reference, the target's
original header and all hashes.

## License

BSD 3-Clause, see [LICENSE](LICENSE).
