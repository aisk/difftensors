# difftensors

Lossless diffs between safetensors files (e.g. an SDXL fine-tune against its base model).

```sh
difftensors diff base.safetensors finetuned.safetensors -o finetuned.stdiff
difftensors apply base.safetensors finetuned.stdiff -o restored.safetensors
```

```python
import difftensors

difftensors.create_diff("base.safetensors", "finetuned.safetensors", "finetuned.stdiff")
difftensors.apply_diff("base.safetensors", "finetuned.stdiff", "restored.safetensors")
```

The restored file is byte-identical to the original target, verified by sha256.

## How it works

- Tensors with the same name, dtype and shape in both files are XORed bitwise; identical tensors are stored as a marker only.
- Other tensors (new, or dtype/shape changed) are stored as-is.
- Payload bytes are byte-shuffled and compressed with zstd (`compression.zstd`, Python 3.14+).
