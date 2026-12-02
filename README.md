# difftensors

English | [中文](README.zh.md) | [日本語](README.ja.md)

Store a safetensors fine-tune (e.g. SDXL) as a diff against its parent model, at about a
quarter of the original size, and load it like the full file. The parent is found and
verified automatically.

## Installation

```sh
pip install difftensors            # or: uv add difftensors
pip install "difftensors[torch]"   # for framework="pt"
uv tool install difftensors        # just the CLI
```

Requires Python 3.11 or later.

## Loading

```python
import difftensors

# Drop-in for safetensors loading (framework="pt" needs `difftensors[torch]`)
sd = difftensors.load_file("finetuned.difftensors", device="cpu")

with difftensors.safe_open("finetuned.difftensors", framework="pt") as f:
    print(f.chain, f.metadata())
    t = f.get_tensor("model.diffusion_model.out.2.weight")
```

Plain `.safetensors` files go through the same API unchanged.

## Creating a diff

```sh
difftensors diff base.safetensors finetuned.safetensors   # -> finetuned.difftensors
```

```python
difftensors.create_diff("base.safetensors", "finetuned.safetensors")
difftensors.apply_diff("finetuned.difftensors")  # -> finetuned.safetensors
```

Each changed F16/F32 tensor's delta is quantized with step `S * rms(delta)` and
compressed. The default `S = 0.25` gives images that differ from the original model's
only in small details; set it with `--lossy S` (`lossy=S`), smaller is larger and more
accurate. Small, 1-D, BF16 and non-finite tensors are stored exactly. The restored model is deterministic and verified
by sha256, so a diff can also serve as the parent of another diff.

## Size and quality

Base model Illustrious-XL v0.1, fine-tune Perfect Illustrious XL v8 (6.46 GiB fp16),
16 renders compared with the original model's:

| `S` | diff size | of original | PSNR | result |
|---|---|---|---|---|
| `0.125` | 2.00 GiB | 30.9% | 25.6 dB | indistinguishable unless side by side |
| `0.25` (default) | 1.70 GiB | 26.3% | 23.8 dB | tiny detail changes |
| `0.5` | 1.44 GiB | 22.4% | 21.5 dB | small detail changes |
| `1.0` | 1.06 GiB | 16.3% | 19.3 dB | details differ, same composition and style |
| `2.0` | 0.73 GiB | 11.2% | 14.4 dB | grainy, color shifts |
| lossless | 4.55 GiB | 70.4% | identical | bit-identical |
| LoRA rank 128 | 0.95 GiB | - | 12.0 dB | different images |

Compressing the fine-tune alone (no diff) gives 82.7%.

"LoRA rank 128" is the common alternative of extracting the fine-tune as a LoRA: the
delta of every layer a LoRA covers is replaced by its best rank-128 approximation (SVD),
as LoRA extraction tools do. It is small, but this delta is close to full rank, so a
rank-128 LoRA keeps only about 37% of its energy and the images change completely.

First seed of each prompt:

| prompt | original<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | `0.125`<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | `0.25`<br>(default)<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | `0.5`<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | `1.0`<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | `2.0`<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | LoRA<br>r128<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | parent<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; |
|---|---|---|---|---|---|---|---|---|
| face close-up | <img src="docs/images/renders/0_original.jpg" width="128"> | <img src="docs/images/renders/0_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/0_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/0_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/0_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/0_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/0_lora-r128.jpg" width="128"> | <img src="docs/images/renders/0_parent.jpg" width="128"> |
| full body, hands | <img src="docs/images/renders/1_original.jpg" width="128"> | <img src="docs/images/renders/1_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/1_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/1_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/1_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/1_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/1_lora-r128.jpg" width="128"> | <img src="docs/images/renders/1_parent.jpg" width="128"> |
| scenery | <img src="docs/images/renders/2_original.jpg" width="128"> | <img src="docs/images/renders/2_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/2_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/2_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/2_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/2_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/2_lora-r128.jpg" width="128"> | <img src="docs/images/renders/2_parent.jpg" width="128"> |
| three girls, cafe | <img src="docs/images/renders/3_original.jpg" width="128"> | <img src="docs/images/renders/3_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/3_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/3_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/3_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/3_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/3_lora-r128.jpg" width="128"> | <img src="docs/images/renders/3_parent.jpg" width="128"> |
| mecha | <img src="docs/images/renders/4_original.jpg" width="128"> | <img src="docs/images/renders/4_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/4_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/4_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/4_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/4_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/4_lora-r128.jpg" width="128"> | <img src="docs/images/renders/4_parent.jpg" width="128"> |
| patterned clothes | <img src="docs/images/renders/5_original.jpg" width="128"> | <img src="docs/images/renders/5_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/5_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/5_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/5_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/5_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/5_lora-r128.jpg" width="128"> | <img src="docs/images/renders/5_parent.jpg" width="128"> |
| low-key lighting | <img src="docs/images/renders/6_original.jpg" width="128"> | <img src="docs/images/renders/6_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/6_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/6_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/6_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/6_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/6_lora-r128.jpg" width="128"> | <img src="docs/images/renders/6_parent.jpg" width="128"> |
| flat color | <img src="docs/images/renders/7_original.jpg" width="128"> | <img src="docs/images/renders/7_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/7_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/7_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/7_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/7_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/7_lora-r128.jpg" width="128"> | <img src="docs/images/renders/7_parent.jpg" width="128"> |

## Lossless diffs

With `--lossless` (`lossy=None`), the diff stores the exact bit-level difference and
restores a byte-identical file, with the original sha256, at a much larger size (70% in
the table above).

```sh
difftensors diff base.safetensors finetuned.safetensors --lossless
```

```python
difftensors.create_diff("base.safetensors", "finetuned.safetensors", lossy=None)
```

## Finding parents

A diff records its parent by file sha256 (the hash Civitai shows) and by the sha256 of
every tensor it uses. Candidates are tried in order: the recorded file name, files in the
diff's directory, then files under the search paths (`search_paths=`, `-s`,
`DIFFTENSORS_PATH`). A re-saved parent with the same tensors also matches. Hashes are
cached in `~/.cache/difftensors/hashes.json` (`DIFFTENSORS_CACHE`).

## CLI

```sh
difftensors diff base.safetensors finetuned.safetensors [--lossy S | --lossless]   # -> finetuned.difftensors
difftensors apply finetuned.difftensors                                            # -> finetuned.safetensors
difftensors chain finetuned.difftensors                                            # show the parent chain
```

`-s DIR` adds a search path; `apply -b BASE` skips the search.

## Format

Tensors that match the parent are stored as the quantized delta, or in lossless mode as
the zigzag-encoded integer difference of their bit patterns, byte-shuffled and compressed
with zstd, one frame per tensor. A JSON index at the end holds the parent reference, the
original header and all hashes.

## License

BSD 3-Clause, see [LICENSE](LICENSE).
