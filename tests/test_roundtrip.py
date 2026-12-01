import hashlib
import shutil

import numpy as np
import pytest
from conftest import write_safetensors

from difftensors import (
    ParentMismatchError,
    ParentNotFoundError,
    apply_diff,
    create_diff,
    load_file,
    main,
    resolve_chain,
    safe_open,
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_roundtrip_finds_parent_by_name(models, tmp_path):
    base_path, target_path, _, _ = models
    diff_path = target_path.with_suffix(".difftensors")

    stats = create_diff(base_path, target_path)
    assert stats.same == 1
    assert stats.xor == 3
    assert sorted(stats.raw_names) == ["dtype_changed", "empty", "new"]

    out = apply_diff(diff_path, tmp_path / "restored.safetensors")
    assert sha(out) == sha(target_path)
    chain = resolve_chain(diff_path)
    assert [link.path for link in chain] == [base_path, diff_path]
    assert [link.match for link in chain] == ["sha256", None]


def test_parent_renamed_found_by_sha256(models, tmp_path):
    base_path, target_path, _, _ = models
    diff_path = target_path.with_suffix(".difftensors")
    create_diff(base_path, target_path)
    renamed = base_path.with_name("renamed.safetensors")
    base_path.rename(renamed)

    chain = resolve_chain(diff_path)
    assert chain[0].path == renamed
    assert chain[0].match == "sha256"
    out = apply_diff(diff_path, tmp_path / "restored.safetensors")
    assert sha(out) == sha(target_path)


def test_parent_resaved_found_by_tensors(models, tmp_path):
    base_path, target_path, base, _ = models
    diff_path = target_path.with_suffix(".difftensors")
    create_diff(base_path, target_path)

    # Same tensor data, but different metadata, order and an unused tensor dropped.
    resaved = dict(reversed(base.items()))
    del resaved["removed"]
    write_safetensors(base_path, resaved, metadata={"converted": "yes"})

    chain = resolve_chain(diff_path)
    assert chain[0].match == "tensors"
    out = apply_diff(diff_path, tmp_path / "restored.safetensors")
    assert sha(out) == sha(target_path)


def test_parent_in_search_path(models, tmp_path, monkeypatch):
    base_path, target_path, _, _ = models
    diff_path = target_path.with_suffix(".difftensors")
    create_diff(base_path, target_path)
    elsewhere = tmp_path / "elsewhere" / "nested"
    elsewhere.mkdir(parents=True)
    shutil.move(base_path, elsewhere / "other_name.safetensors")

    with pytest.raises(ParentNotFoundError):
        resolve_chain(diff_path)
    assert resolve_chain(diff_path, search_paths=[tmp_path / "elsewhere"])[0].match == "sha256"
    monkeypatch.setenv("DIFFTENSORS_PATH", str(tmp_path / "elsewhere"))
    assert resolve_chain(diff_path)[0].path == elsewhere / "other_name.safetensors"


def test_wrong_parent(models, tmp_path):
    base_path, target_path, base, _ = models
    diff_path = target_path.with_suffix(".difftensors")
    create_diff(base_path, target_path)

    changed = dict(base)
    w1 = base["unet.w1"][1].copy()
    w1[0, 0] += 1
    changed["unet.w1"] = ("F16", w1)
    write_safetensors(base_path, changed)
    target_path.unlink()  # the target itself must not be mistaken for the parent

    with pytest.raises(ParentNotFoundError):
        apply_diff(diff_path, tmp_path / "restored.safetensors")
    with pytest.raises(ParentMismatchError):
        apply_diff(diff_path, tmp_path / "restored.safetensors", base=base_path)
    assert not (tmp_path / "restored.safetensors").exists()


def test_multi_level_chain(models, tmp_path):
    base_path, target_path, _, target = models
    d = base_path.parent
    a_diff = target_path.with_suffix(".difftensors")
    create_diff(base_path, target_path)

    # Second level: diff against the first diff, not against a safetensors file.
    child = dict(target)
    child["unet.w2"] = ("F32", target["unet.w2"][1] * np.float32(1.5))
    child_path = d / "child.safetensors"
    write_safetensors(child_path, child)
    child_diff = d / "child.difftensors"
    stats = create_diff(a_diff, child_path)
    assert stats.xor == 1 and stats.raw == 0

    # Keep only the root base and the two diffs.
    child_ref = child_path.read_bytes()
    target_path.unlink()
    child_path.unlink()

    chain = resolve_chain(child_diff)
    assert [link.path for link in chain] == [base_path, a_diff, child_diff]

    out = apply_diff(child_diff, tmp_path / "child_restored.safetensors")
    assert out.read_bytes() == child_ref

    with safe_open(child_diff, framework="np") as f:
        assert f.keys() == sorted(child)
        np.testing.assert_array_equal(f.get_tensor("unet.w2"), child["unet.w2"][1])
        np.testing.assert_array_equal(f.get_tensor("vae.w"), child["vae.w"][1])
        with pytest.raises(TypeError):
            f.get_tensor("unet.bf")  # bf16 needs torch


def test_load_file_torch(models):
    torch = pytest.importorskip("torch")
    base_path, target_path, _, target = models
    diff_path = target_path.with_suffix(".difftensors")
    create_diff(base_path, target_path)

    sd = load_file(diff_path)
    ref = load_file(target_path)  # plain safetensors passes through
    assert sd.keys() == ref.keys() == target.keys()
    for name, (_, arr) in target.items():
        a, b = sd[name], ref[name]
        assert a.dtype == b.dtype
        assert torch.equal(a.flatten().view(torch.uint8), b.flatten().view(torch.uint8))  # NaN-safe
        assert tuple(sd[name].shape) == arr.shape
    assert sd["unet.bf"].dtype == torch.bfloat16
    np.testing.assert_array_equal(
        sd["unet.bf"].view(torch.int16).numpy().view(np.uint16), target["unet.bf"][1]
    )
    with safe_open(diff_path) as f:
        assert f.metadata() == {"name": "finetune ✓"}


def test_corrupted_chunk_detected(models, tmp_path):
    base_path, target_path, _, _ = models
    diff_path = target_path.with_suffix(".difftensors")
    create_diff(base_path, target_path)
    with safe_open(diff_path, framework="np") as f:
        entry = f._node.diff.entries["unet.w1"]
    data = bytearray(diff_path.read_bytes())
    data[entry.offset + entry.length // 2] ^= 0xFF
    diff_path.write_bytes(bytes(data))

    with pytest.raises(Exception):
        apply_diff(diff_path, tmp_path / "restored.safetensors")
    with safe_open(diff_path, framework="np") as f, pytest.raises(Exception) as exc:
        f.get_tensor("unet.w1")
    assert exc.type is not KeyError


def test_cli(models, tmp_path, capsys):
    base_path, target_path, _, _ = models
    diff_path = tmp_path / "x.difftensors"
    out_path = tmp_path / "restored.safetensors"
    main(["diff", str(base_path), str(target_path), "-o", str(diff_path)])
    main(["chain", str(diff_path), "-s", str(base_path.parent)])
    main(["apply", str(diff_path), "-o", str(out_path), "-b", str(base_path)])
    assert sha(out_path) == sha(target_path)
    output = capsys.readouterr().out
    assert "matched by sha256" in output
    assert "sha256 verified" in output
