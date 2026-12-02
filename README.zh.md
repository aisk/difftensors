# difftensors

[English](README.md) | 中文 | [日本語](README.ja.md)

把 safetensors 微调模型（比如 SDXL）存成相对父模型的 diff，体积约为原文件的四分之一，加载时和完整文件一样用。父模型会自动查找并校验。

## 加载

```python
import difftensors

# Drop-in for safetensors loading (framework="pt" needs `difftensors[torch]`)
sd = difftensors.load_file("finetuned.difftensors", device="cpu")

with difftensors.safe_open("finetuned.difftensors", framework="pt") as f:
    print(f.chain, f.metadata())
    t = f.get_tensor("model.diffusion_model.out.2.weight")
```

普通的 `.safetensors` 文件也能用同一套 API 直接加载。

## 创建 diff

```sh
difftensors diff base.safetensors finetuned.safetensors   # -> finetuned.difftensors
```

```python
difftensors.create_diff("base.safetensors", "finetuned.safetensors")
difftensors.apply_diff("finetuned.difftensors")  # -> finetuned.safetensors
```

每个有改动的 F16/F32 张量，其差值按步长 `S * rms(delta)` 量化后压缩。默认的 `S = 0.25` 出图和原模型只有细节上的差别；可以用 `--lossy S`（`lossy=S`）调整，`S` 越小，文件越大、越精确。小张量、1 维张量、BF16 张量和含非有限值的张量按原样精确存储。还原出的模型是确定的，并经过 sha256 校验，所以 diff 也可以作为其他 diff 的父模型。

## 体积与效果

父模型 Illustrious-XL v0.1，微调模型 Perfect Illustrious XL v8（6.46 GiB fp16），与原模型的 16 张出图对比：

| `S` | diff 大小 | 占原文件 | PSNR | 效果 |
|---|---|---|---|---|
| `0.125` | 2.00 GiB | 30.9% | 25.6 dB | 不并排对比看不出区别 |
| `0.25`（默认） | 1.70 GiB | 26.3% | 23.8 dB | 细节有很小的变化 |
| `0.5` | 1.44 GiB | 22.4% | 21.5 dB | 细节有小变化 |
| `1.0` | 1.06 GiB | 16.3% | 19.3 dB | 细节不同，构图和画风一致 |
| `2.0` | 0.73 GiB | 11.2% | 14.4 dB | 出现颗粒感和偏色 |
| 无损 | 4.55 GiB | 70.4% | 完全相同 | 逐字节还原 |
| LoRA rank 128 | 0.95 GiB | - | 12.0 dB | 出来的是另一张图 |

不做 diff、直接压缩微调模型是 82.7%。LoRA 无法替代：这个差值接近满秩。

每个 prompt 取第一个 seed：

| prompt | 原模型<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | `0.125`<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | `0.25`<br>（默认）<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | `0.5`<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | `1.0`<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | `2.0`<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | LoRA<br>r128<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | 父模型<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; |
|---|---|---|---|---|---|---|---|---|
| 面部特写 | <img src="docs/images/renders/0_original.jpg" width="128"> | <img src="docs/images/renders/0_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/0_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/0_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/0_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/0_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/0_lora-r128.jpg" width="128"> | <img src="docs/images/renders/0_parent.jpg" width="128"> |
| 全身、手部 | <img src="docs/images/renders/1_original.jpg" width="128"> | <img src="docs/images/renders/1_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/1_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/1_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/1_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/1_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/1_lora-r128.jpg" width="128"> | <img src="docs/images/renders/1_parent.jpg" width="128"> |
| 风景 | <img src="docs/images/renders/2_original.jpg" width="128"> | <img src="docs/images/renders/2_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/2_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/2_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/2_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/2_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/2_lora-r128.jpg" width="128"> | <img src="docs/images/renders/2_parent.jpg" width="128"> |
| 三人、咖啡馆 | <img src="docs/images/renders/3_original.jpg" width="128"> | <img src="docs/images/renders/3_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/3_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/3_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/3_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/3_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/3_lora-r128.jpg" width="128"> | <img src="docs/images/renders/3_parent.jpg" width="128"> |
| 机甲 | <img src="docs/images/renders/4_original.jpg" width="128"> | <img src="docs/images/renders/4_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/4_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/4_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/4_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/4_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/4_lora-r128.jpg" width="128"> | <img src="docs/images/renders/4_parent.jpg" width="128"> |
| 图案服装 | <img src="docs/images/renders/5_original.jpg" width="128"> | <img src="docs/images/renders/5_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/5_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/5_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/5_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/5_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/5_lora-r128.jpg" width="128"> | <img src="docs/images/renders/5_parent.jpg" width="128"> |
| 低调光 | <img src="docs/images/renders/6_original.jpg" width="128"> | <img src="docs/images/renders/6_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/6_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/6_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/6_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/6_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/6_lora-r128.jpg" width="128"> | <img src="docs/images/renders/6_parent.jpg" width="128"> |
| 平涂 | <img src="docs/images/renders/7_original.jpg" width="128"> | <img src="docs/images/renders/7_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/7_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/7_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/7_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/7_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/7_lora-r128.jpg" width="128"> | <img src="docs/images/renders/7_parent.jpg" width="128"> |

## 无损 diff

使用 `--lossless`（`lossy=None`）时，diff 存的是精确的位级差值，能逐字节还原原文件，sha256 也和原文件一致，但体积大得多（上表中为 70%）。

```sh
difftensors diff base.safetensors finetuned.safetensors --lossless
```

```python
difftensors.create_diff("base.safetensors", "finetuned.safetensors", lossy=None)
```

## 查找父模型

diff 用整个文件的 sha256（也就是 Civitai 上显示的哈希）和用到的每个张量的 sha256 记录父模型。查找顺序是：记录的文件名、diff 所在目录里的文件、搜索路径（`search_paths=`、`-s`、`DIFFTENSORS_PATH`）下的文件。重新保存过但张量相同的父模型也能匹配。哈希缓存在 `~/.cache/difftensors/hashes.json`（可用 `DIFFTENSORS_CACHE` 修改）。

## 命令行

```sh
difftensors diff base.safetensors finetuned.safetensors [--lossy S | --lossless]   # -> finetuned.difftensors
difftensors apply finetuned.difftensors                                 # -> finetuned.safetensors
difftensors chain finetuned.difftensors                                 # show the parent chain
```

`-s DIR` 添加搜索路径；`apply -b BASE` 直接指定父模型，跳过查找。

## 格式

与父模型对应的张量，存的是量化后的差值（无损模式下是位模式整数差的 zigzag 编码），经过字节重排后用 zstd 压缩，每个张量一帧。文件末尾的 JSON 索引保存父模型引用、原始文件头和所有哈希。

## 许可证

BSD 3-Clause，见 [LICENSE](LICENSE)。
