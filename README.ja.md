# difftensors

[English](README.md) | [中文](README.zh.md) | 日本語

SDXL などのファインチューンモデル（safetensors）を、親モデルとの差分として保存するライブラリ兼 CLI です。サイズは元の約 4 分の 1 になり、通常のファイルと同じように読み込めます。親モデルは自動で探して検証します。

## インストール

```sh
pip install difftensors            # or: uv add difftensors
pip install "difftensors[torch]"   # for framework="pt"
uv tool install difftensors        # just the CLI
```

Python 3.11 以降が必要です。

## 読み込み

```python
import difftensors

# Drop-in for safetensors loading (framework="pt" needs `difftensors[torch]`)
sd = difftensors.load_file("finetuned.difftensors", device="cpu")

with difftensors.safe_open("finetuned.difftensors", framework="pt") as f:
    print(f.chain, f.metadata())
    t = f.get_tensor("model.diffusion_model.out.2.weight")
```

通常の `.safetensors` ファイルも、同じ API でそのまま読み込めます。

## 差分の作成

```sh
difftensors diff base.safetensors finetuned.safetensors   # -> finetuned.difftensors
```

```python
difftensors.create_diff("base.safetensors", "finetuned.safetensors")
difftensors.apply_diff("finetuned.difftensors")  # -> finetuned.safetensors
```

値が変わった F16/F32 テンソルは、差分（delta）をステップ幅 `S * rms(delta)` で量子化してから圧縮します。既定値の `S = 0.25` なら、生成画像は元のモデルと比べて細部がわずかに変わる程度です。`S` は `--lossy S`（Python では `lossy=S`）で指定でき、小さくするほど精度が上がり、そのぶんファイルは大きくなります。サイズの小さいテンソル、1 次元のテンソル、BF16 のテンソル、非有限値を含むテンソルは、量子化せずにそのまま保存します。復元結果は決定的で、sha256 による検証も行うため、差分をさらに別の差分の親として使うこともできます。

## サイズと品質

ベースモデルに Illustrious-XL v0.1、ファインチューンモデルに Perfect Illustrious XL v8（6.46 GiB、fp16）を使い、16 枚の生成画像を元のモデルのものと比較しました。

| `S` | 差分サイズ | 元サイズ比 | PSNR | 見た目 |
|---|---|---|---|---|
| `0.125` | 2.00 GiB | 30.9% | 25.6 dB | 並べて見比べないと違いが分からない |
| `0.25`（既定） | 1.70 GiB | 26.3% | 23.8 dB | 細部がごくわずかに変わる |
| `0.5` | 1.44 GiB | 22.4% | 21.5 dB | 細部が少し変わる |
| `1.0` | 1.06 GiB | 16.3% | 19.3 dB | 細部は変わるが、構図と画風は同じ |
| `2.0` | 0.73 GiB | 11.2% | 14.4 dB | ざらつきや色ずれが出る |
| 可逆 | 4.55 GiB | 70.4% | 完全一致 | ビット単位で一致 |
| LoRA rank 128 | 0.95 GiB | - | 12.0 dB | 別の画像になる |

差分を取らず、ファインチューンモデルを単体で圧縮した場合は 82.7% です。

「LoRA rank 128」は、ファインチューンの差分を LoRA として抽出するという、よく使われる別の方法です。LoRA 抽出ツールと同じように、LoRA の対象になる各層の差分を、SVD で求めた rank 128 の最良近似に置き換えています。サイズは小さくなりますが、この差分はほぼフルランクなので、rank 128 の LoRA には差分のエネルギーの約 37% しか残らず、生成画像はまったく別物になります。

各 prompt の 1 つ目の seed で生成した画像です。

| prompt | 元モデル<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | `0.125`<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | `0.25`<br>（既定）<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | `0.5`<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | `1.0`<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | `2.0`<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | LoRA<br>r128<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | 親モデル<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; |
|---|---|---|---|---|---|---|---|---|
| 顔のアップ | <img src="docs/images/renders/0_original.jpg" width="128"> | <img src="docs/images/renders/0_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/0_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/0_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/0_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/0_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/0_lora-r128.jpg" width="128"> | <img src="docs/images/renders/0_parent.jpg" width="128"> |
| 全身と手 | <img src="docs/images/renders/1_original.jpg" width="128"> | <img src="docs/images/renders/1_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/1_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/1_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/1_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/1_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/1_lora-r128.jpg" width="128"> | <img src="docs/images/renders/1_parent.jpg" width="128"> |
| 風景 | <img src="docs/images/renders/2_original.jpg" width="128"> | <img src="docs/images/renders/2_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/2_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/2_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/2_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/2_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/2_lora-r128.jpg" width="128"> | <img src="docs/images/renders/2_parent.jpg" width="128"> |
| カフェの 3 人 | <img src="docs/images/renders/3_original.jpg" width="128"> | <img src="docs/images/renders/3_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/3_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/3_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/3_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/3_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/3_lora-r128.jpg" width="128"> | <img src="docs/images/renders/3_parent.jpg" width="128"> |
| メカ | <img src="docs/images/renders/4_original.jpg" width="128"> | <img src="docs/images/renders/4_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/4_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/4_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/4_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/4_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/4_lora-r128.jpg" width="128"> | <img src="docs/images/renders/4_parent.jpg" width="128"> |
| 柄物の服 | <img src="docs/images/renders/5_original.jpg" width="128"> | <img src="docs/images/renders/5_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/5_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/5_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/5_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/5_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/5_lora-r128.jpg" width="128"> | <img src="docs/images/renders/5_parent.jpg" width="128"> |
| ローキー照明 | <img src="docs/images/renders/6_original.jpg" width="128"> | <img src="docs/images/renders/6_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/6_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/6_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/6_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/6_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/6_lora-r128.jpg" width="128"> | <img src="docs/images/renders/6_parent.jpg" width="128"> |
| フラットカラー | <img src="docs/images/renders/7_original.jpg" width="128"> | <img src="docs/images/renders/7_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/7_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/7_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/7_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/7_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/7_lora-r128.jpg" width="128"> | <img src="docs/images/renders/7_parent.jpg" width="128"> |

## 可逆差分

`--lossless`（Python では `lossy=None`）を指定すると、ビット単位の差分をそのまま保存します。復元したファイルは元のファイルとバイト単位で一致し、sha256 も変わりません。そのぶんサイズはかなり大きくなります（上の表では 70%）。

```sh
difftensors diff base.safetensors finetuned.safetensors --lossless
```

```python
difftensors.create_diff("base.safetensors", "finetuned.safetensors", lossy=None)
```

## 親モデルの検索

差分には、親モデルのファイル全体の sha256（Civitai に表示されるハッシュ）と、参照する各テンソルの sha256 が記録されています。親モデルの候補は、記録されているファイル名、差分と同じディレクトリにあるファイル、検索パス（`search_paths=`、`-s`、`DIFFTENSORS_PATH`）以下のファイルの順に調べます。保存し直された親モデルでも、テンソルの内容が同じであれば一致とみなします。ハッシュは `~/.cache/difftensors/hashes.json` にキャッシュされます（`DIFFTENSORS_CACHE` で変更可能）。

## CLI

```sh
difftensors diff base.safetensors finetuned.safetensors [--lossy S | --lossless]   # -> finetuned.difftensors
difftensors apply finetuned.difftensors                                            # -> finetuned.safetensors
difftensors chain finetuned.difftensors                                            # show the parent chain
```

`-s DIR` で検索パスを追加できます。`apply -b BASE` で親モデルを直接指定した場合、検索は行いません。

## フォーマット

親モデルに対応するテンソルがある場合は、量子化した差分を保存します。可逆モードでは、ビットパターンを整数として引き算した結果を zigzag エンコードしたものになります。どちらもバイトシャッフルしたうえで zstd で圧縮し、テンソルごとに 1 フレームとして格納します。ファイル末尾の JSON インデックスには、親モデルへの参照、元のヘッダー、すべてのハッシュが入っています。

## ライセンス

BSD 3-Clause License です。詳しくは [LICENSE](LICENSE) をご覧ください。
