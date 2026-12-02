# difftensors

[English](README.md) | [中文](README.zh.md) | 日本語

safetensors のファインチューンモデル（SDXL など）を親モデルとの差分として元の約 4 分の 1 のサイズで保存し、完全なファイルと同じように読み込めます。親モデルは自動で検索・検証されます。

## 読み込み

```python
import difftensors

# Drop-in for safetensors loading (framework="pt" needs `difftensors[torch]`)
sd = difftensors.load_file("finetuned.difftensors", device="cpu")

with difftensors.safe_open("finetuned.difftensors", framework="pt") as f:
    print(f.chain, f.metadata())
    t = f.get_tensor("model.diffusion_model.out.2.weight")
```

通常の `.safetensors` ファイルも同じ API でそのまま読み込めます。

## 差分の作成

```sh
difftensors diff base.safetensors finetuned.safetensors   # -> finetuned.difftensors
```

```python
difftensors.create_diff("base.safetensors", "finetuned.safetensors")
difftensors.apply_diff("finetuned.difftensors")  # -> finetuned.safetensors
```

変更のある F16/F32 テンソルの差分を、ステップ `S * rms(delta)` で量子化してから圧縮します。既定の `S = 0.25` では、生成画像は元モデルと細部が少し違う程度です。`--lossy S`（`lossy=S`）で変更でき、`S` が小さいほどファイルは大きく、精度は高くなります。小さいテンソル、1 次元テンソル、BF16、非有限値を含むテンソルはそのまま正確に保存します。復元されるモデルは決定的で sha256 で検証されるため、差分を別の差分の親にもできます。

## サイズと品質

親モデル Illustrious-XL v0.1、ファインチューン Perfect Illustrious XL v8（6.46 GiB fp16）で、元モデルの 16 枚の生成画像と比較：

| `S` | 差分サイズ | 元ファイル比 | PSNR | 結果 |
|---|---|---|---|---|
| `0.125` | 2.00 GiB | 30.9% | 25.6 dB | 並べないと区別できない |
| `0.25`（既定） | 1.70 GiB | 26.3% | 23.8 dB | ごく小さな細部の変化 |
| `0.5` | 1.44 GiB | 22.4% | 21.5 dB | 細部が少し変わる |
| `1.0` | 1.06 GiB | 16.3% | 19.3 dB | 細部は違うが構図と画風は同じ |
| `2.0` | 0.73 GiB | 11.2% | 14.4 dB | ざらつきと色ずれ |
| 可逆 | 4.55 GiB | 70.4% | 完全一致 | バイト単位で一致 |
| LoRA rank 128 | 0.95 GiB | - | 12.0 dB | 別の画像になる |

差分を取らずにファインチューンモデルだけを圧縮すると 82.7% です。この差分はほぼフルランクなので、LoRA では代わりになりません。

各 prompt の最初の seed：

| prompt | 元モデル<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | `0.125`<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | `0.25`<br>（既定）<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | `0.5`<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | `1.0`<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | `2.0`<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | LoRA<br>r128<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | 親モデル<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; |
|---|---|---|---|---|---|---|---|---|
| 顔のアップ | <img src="docs/images/renders/0_original.jpg" width="128"> | <img src="docs/images/renders/0_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/0_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/0_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/0_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/0_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/0_lora-r128.jpg" width="128"> | <img src="docs/images/renders/0_parent.jpg" width="128"> |
| 全身・手 | <img src="docs/images/renders/1_original.jpg" width="128"> | <img src="docs/images/renders/1_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/1_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/1_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/1_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/1_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/1_lora-r128.jpg" width="128"> | <img src="docs/images/renders/1_parent.jpg" width="128"> |
| 風景 | <img src="docs/images/renders/2_original.jpg" width="128"> | <img src="docs/images/renders/2_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/2_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/2_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/2_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/2_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/2_lora-r128.jpg" width="128"> | <img src="docs/images/renders/2_parent.jpg" width="128"> |
| 3人・カフェ | <img src="docs/images/renders/3_original.jpg" width="128"> | <img src="docs/images/renders/3_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/3_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/3_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/3_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/3_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/3_lora-r128.jpg" width="128"> | <img src="docs/images/renders/3_parent.jpg" width="128"> |
| メカ | <img src="docs/images/renders/4_original.jpg" width="128"> | <img src="docs/images/renders/4_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/4_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/4_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/4_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/4_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/4_lora-r128.jpg" width="128"> | <img src="docs/images/renders/4_parent.jpg" width="128"> |
| 柄物の服 | <img src="docs/images/renders/5_original.jpg" width="128"> | <img src="docs/images/renders/5_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/5_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/5_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/5_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/5_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/5_lora-r128.jpg" width="128"> | <img src="docs/images/renders/5_parent.jpg" width="128"> |
| ローキー照明 | <img src="docs/images/renders/6_original.jpg" width="128"> | <img src="docs/images/renders/6_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/6_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/6_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/6_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/6_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/6_lora-r128.jpg" width="128"> | <img src="docs/images/renders/6_parent.jpg" width="128"> |
| フラットカラー | <img src="docs/images/renders/7_original.jpg" width="128"> | <img src="docs/images/renders/7_lossy-0.125.jpg" width="128"> | <img src="docs/images/renders/7_lossy-0.25.jpg" width="128"> | <img src="docs/images/renders/7_lossy-0.5.jpg" width="128"> | <img src="docs/images/renders/7_lossy-1.0.jpg" width="128"> | <img src="docs/images/renders/7_lossy-2.0.jpg" width="128"> | <img src="docs/images/renders/7_lora-r128.jpg" width="128"> | <img src="docs/images/renders/7_parent.jpg" width="128"> |

## 可逆差分

`--lossless`（`lossy=None`）を使うと、ビット単位の正確な差分を保存し、元のファイルを sha256 も含めてバイト単位で復元します。ただしサイズはかなり大きくなります（上の表では 70%）。

```sh
difftensors diff base.safetensors finetuned.safetensors --lossless
```

```python
difftensors.create_diff("base.safetensors", "finetuned.safetensors", lossy=None)
```

## 親モデルの検索

差分は、親ファイル全体の sha256（Civitai に表示されるハッシュ）と、使用する各テンソルの sha256 で親を記録します。検索順は、記録されたファイル名、差分と同じディレクトリのファイル、検索パス（`search_paths=`、`-s`、`DIFFTENSORS_PATH`）以下のファイルです。保存し直してもテンソルが同じなら一致とみなします。ハッシュは `~/.cache/difftensors/hashes.json` にキャッシュされます（`DIFFTENSORS_CACHE` で変更可能）。

## CLI

```sh
difftensors diff base.safetensors finetuned.safetensors [--lossy S | --lossless]   # -> finetuned.difftensors
difftensors apply finetuned.difftensors                                 # -> finetuned.safetensors
difftensors chain finetuned.difftensors                                 # show the parent chain
```

`-s DIR` で検索パスを追加し、`apply -b BASE` で親を直接指定して検索を省略します。

## フォーマット

親と対応するテンソルは、量子化した差分（可逆モードではビットパターンの整数差を zigzag 符号化したもの）を、バイトシャッフルしてテンソルごとに 1 フレームの zstd で圧縮します。ファイル末尾の JSON インデックスに、親の参照、元のヘッダー、すべてのハッシュを保存します。

## ライセンス

BSD 3-Clause。[LICENSE](LICENSE) を参照してください。
