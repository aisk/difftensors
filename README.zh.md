# difftensors

[English](README.md) | 中文 | [日本語](README.ja.md)

把 safetensors 微调模型（如 SDXL）存成相对于父模型的 diff，体积只有原文件的四分之一左右，用起来和完整的模型文件没有区别。加载时会自动找到父模型并校验。

## 安装

```sh
pip install difftensors            # or: uv add difftensors
pip install "difftensors[torch]"   # for framework="pt"
uv tool install difftensors        # just the CLI
```

需要 Python 3.15 及以上版本。

## 加载

```python
import difftensors

# Drop-in for safetensors loading (framework="pt" needs `difftensors[torch]`)
sd = difftensors.load_file("finetuned.difftensors", device="cpu")

with difftensors.safe_open("finetuned.difftensors", framework="pt") as f:
    print(f.chain, f.metadata())
    t = f.get_tensor("model.diffusion_model.out.2.weight")
```

普通的 `.safetensors` 文件也走同一套 API，用法不变。

## 生成 diff

```sh
difftensors diff base.safetensors finetuned.safetensors   # -> finetuned.difftensors
```

```python
difftensors.create_diff("base.safetensors", "finetuned.safetensors")
difftensors.apply_diff("finetuned.difftensors")  # -> finetuned.safetensors
```

对每个有改动的 F16/F32 张量，先以 `S * rms(delta)` 为步长量化差值，再做压缩。默认 `S = 0.25`，出图和原模型相比只有细节上的细微差别；可以用 `--lossy S`（`lossy=S`）调整，`S` 越小精度越高，文件也越大。体积很小的张量、一维张量、BF16 张量，以及含 NaN 或 Inf 的张量不做量化，原样保存。还原结果是确定的，并且会用 sha256 校验，所以一个 diff 还可以再当作另一个 diff 的父模型。

## 体积与画质

底模为 Illustrious-XL v0.1，微调模型为 Perfect Illustrious XL v8（fp16，6.46 GiB）。下表是 16 张出图与原模型出图对比的结果：

| `S` | diff 体积 | 占原文件 | PSNR | 效果 |
|---|---|---|---|---|
| `0.125` | 2.00 GiB | 30.9% | 25.6 dB | 不并排比较看不出差别 |
| `0.25`（默认） | 1.70 GiB | 26.3% | 23.8 dB | 细节有极轻微的变化 |
| `0.5` | 1.44 GiB | 22.4% | 21.5 dB | 细节略有变化 |
| `1.0` | 1.06 GiB | 16.3% | 19.3 dB | 细节不同，构图和画风不变 |
| `2.0` | 0.73 GiB | 11.2% | 14.4 dB | 有颗粒感，偏色 |
| 无损 | 4.55 GiB | 70.4% | 完全一致 | 逐位一致 |
| LoRA rank 128 | 0.95 GiB | - | 12.0 dB | 出图完全不一样 |

如果不做 diff，只压缩微调模型本身，体积是原文件的 82.7%。

“LoRA rank 128”是另一种常见做法：把微调模型提取成 LoRA。具体来说，就是像各种 LoRA 提取工具那样，把 LoRA 能覆盖的每一层的差值换成它的最佳 rank 128 近似（SVD）。这样得到的文件确实小，但这里的差值接近满秩，rank 128 的 LoRA 只能保留大约 37% 的能量，出图会完全变样。

每个 prompt 第一个 seed 的出图：

| prompt | 原模型<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | `0.125`<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | `0.25`<br>（默认）<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | `0.5`<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | `1.0`<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | `2.0`<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | LoRA<br>r128<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | 父模型<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; |
|---|---|---|---|---|---|---|---|---|
| 面部特写 | <img src="docs/images/renders/0_original.jpg" width="128"> | <img src="docs/images/renders/0_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/0_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/0_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/0_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/0_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/0_lora-r128.jpg" width="128"> | <img src="docs/images/renders/0_parent.jpg" width="128"> |
| 全身、手部 | <img src="docs/images/renders/1_original.jpg" width="128"> | <img src="docs/images/renders/1_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/1_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/1_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/1_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/1_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/1_lora-r128.jpg" width="128"> | <img src="docs/images/renders/1_parent.jpg" width="128"> |
| 风景 | <img src="docs/images/renders/2_original.jpg" width="128"> | <img src="docs/images/renders/2_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/2_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/2_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/2_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/2_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/2_lora-r128.jpg" width="128"> | <img src="docs/images/renders/2_parent.jpg" width="128"> |
| 三个女孩、咖啡馆 | <img src="docs/images/renders/3_original.jpg" width="128"> | <img src="docs/images/renders/3_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/3_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/3_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/3_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/3_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/3_lora-r128.jpg" width="128"> | <img src="docs/images/renders/3_parent.jpg" width="128"> |
| 机甲 | <img src="docs/images/renders/4_original.jpg" width="128"> | <img src="docs/images/renders/4_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/4_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/4_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/4_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/4_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/4_lora-r128.jpg" width="128"> | <img src="docs/images/renders/4_parent.jpg" width="128"> |
| 花纹服装 | <img src="docs/images/renders/5_original.jpg" width="128"> | <img src="docs/images/renders/5_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/5_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/5_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/5_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/5_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/5_lora-r128.jpg" width="128"> | <img src="docs/images/renders/5_parent.jpg" width="128"> |
| 暗调光影 | <img src="docs/images/renders/6_original.jpg" width="128"> | <img src="docs/images/renders/6_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/6_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/6_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/6_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/6_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/6_lora-r128.jpg" width="128"> | <img src="docs/images/renders/6_parent.jpg" width="128"> |
| 平涂 | <img src="docs/images/renders/7_original.jpg" width="128"> | <img src="docs/images/renders/7_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/7_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/7_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/7_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/7_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/7_lora-r128.jpg" width="128"> | <img src="docs/images/renders/7_parent.jpg" width="128"> |

## 无损 diff

加上 `--lossless`（`lossy=None`）后，diff 保存的是逐位的精确差值，还原出来的文件和原文件逐字节一致，sha256 也相同，代价是体积大得多（上表中为 70%）。

```sh
difftensors diff base.safetensors finetuned.safetensors --lossless
```

```python
difftensors.create_diff("base.safetensors", "finetuned.safetensors", lossy=None)
```

## 查找父模型

diff 里记录了父模型的文件 sha256（就是 Civitai 上显示的那个哈希），以及所用到的每个张量的 sha256。查找时依次尝试：记录的文件名、diff 所在目录下的文件、搜索路径（`search_paths=`、`-s`、`DIFFTENSORS_PATH`）下的文件。父模型即使重新保存过，只要张量没变，照样能匹配上。算过的哈希会缓存到 `~/.cache/difftensors/hashes.json`（可通过 `DIFFTENSORS_CACHE` 修改）。

## 命令行

```sh
difftensors diff base.safetensors finetuned.safetensors [--lossy S | --lossless]   # -> finetuned.difftensors
difftensors apply finetuned.difftensors                                            # -> finetuned.safetensors
difftensors chain finetuned.difftensors                                            # show the parent chain
```

`-s DIR` 用来追加搜索路径；`apply -b BASE` 直接指定父模型，不再查找。

## 格式

能和父模型对上的张量只存量化后的差值；无损模式下存的则是两边位模式的整数差，并做 zigzag 编码。这些数据先做字节重排（byte shuffle），再用 zstd 压缩，每个张量一帧。文件末尾有一份 JSON 索引，记录父模型的引用信息、原始 header 和全部哈希。

## 许可证

BSD 3-Clause，详见 [LICENSE](LICENSE)。
