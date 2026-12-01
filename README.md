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

## Format

Tensors with the same name, dtype and shape as in the parent are XORed bitwise; identical
tensors are stored as a marker only; others are stored as-is. Payloads are byte-shuffled
and compressed with zstd (`compression.zstd`). A JSON index at the end of the file holds
the parent reference, the target's original header and all hashes.

## License

BSD 3-Clause, see [LICENSE](LICENSE).
