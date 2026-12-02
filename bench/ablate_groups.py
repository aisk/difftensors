"""Group ablation for lossy mode: which parts of an SDXL checkpoint tolerate quantization.

Tensors are split into groups by name (several partitions: by component, by
UNet block, by UNet layer role). For each group a checkpoint is built in
which only that group is quantized at step ``S * rms(delta)`` (mode "only"),
or in which everything except that group is (mode "except"). Each checkpoint
is rendered with the fixed prompts/seeds of render_eval.py and compared with
renders of the exact target. Sizes come from compressing every tensor the
way create_diff does, so a group's cost and its effect on images can be put
side by side.

Subcommands:
  groups   list groups with tensor counts and sizes (reads headers only)
  sizes    compressed size and weight-space error of every tensor at several S
  run      for each group: build the ablated checkpoint, render it, delete it
  report   join sizes and image metrics into a table

Typical use (from the repo root; ComfyUI must be installed, see render_eval.py):
  uv run --with pillow python bench/ablate_groups.py groups BASE TARGET
  uv run --with pillow python bench/ablate_groups.py sizes BASE TARGET
  uv run --with pillow python bench/render_eval.py serve start
  uv run --with pillow python bench/ablate_groups.py run BASE TARGET --target-ckpt NAME
  uv run --with pillow python bench/ablate_groups.py report
  uv run --with pillow python bench/render_eval.py serve stop

Work files go to $DIFFTENSORS_BENCH_WORK (default ~/difftensors-bench). Only
one ablated checkpoint (the size of the target) exists on disk at a time.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np

import render_eval as rv
from difftensors.format import DEFAULT_LEVEL, delta_encode, encode_chunk
from difftensors.parallel import ordered_map
from difftensors.quant import MIN_NUMEL, quantize
from difftensors.safetensors_io import SafetensorsFile, TensorInfo

SIZES_PATH = rv.WORK / "sizes.json"
VARIANTS_PATH = rv.WORK / "variants.jsonl"
REPORT_PATH = rv.WORK / "ablation.md"
REF_LABEL = "original"
DEFAULT_SIZES_S = (0.125, 0.25, 0.5, 1.0, 2.0)
DEFAULT_PROBE_S = 1.0

# Groups are tried in order and the first match wins. Patterns use re.search on
# the full tensor name (SDXL checkpoint naming, as in the .safetensors file).
U = r"^model\.diffusion_model\."
UR = U + r".*"  # any UNet tensor, followed by a role pattern
PARTITIONS: dict[str, list[tuple[str, str]]] = {
    "component": [
        ("te1", r"^conditioner\.embedders\.0\."),  # CLIP ViT-L
        ("te2", r"^conditioner\.embedders\.1\."),  # OpenCLIP ViT-bigG
        ("vae", r"^first_stage_model\."),
        ("unet", U),
    ],
    "unet_block": [
        ("io", U + r"(input_blocks\.0\.|out\.)"),  # conv_in, final norm + conv_out
        ("emb", U + r"(time_embed|label_emb)\."),
        ("in0", U + r"input_blocks\.[1-3]\."),  # highest resolution
        ("in1", U + r"input_blocks\.[4-6]\."),
        ("in2", U + r"input_blocks\.[78]\."),
        ("mid", U + r"middle_block\."),
        ("out2", U + r"output_blocks\.[0-2]\."),
        ("out1", U + r"output_blocks\.[3-5]\."),
        ("out0", U + r"output_blocks\.[6-8]\."),  # highest resolution
    ],
    "unet_role": [
        ("io", U + r"(input_blocks\.0\.|out\.)"),
        ("emb", U + r"(time_embed|label_emb)\."),
        ("attn1", UR + r"\.attn1\."),  # self-attention
        ("attn2_kv", UR + r"\.attn2\.to_[kv]\."),  # cross-attention on text tokens
        ("attn2_qo", UR + r"\.attn2\.(to_q|to_out)\."),
        ("ff", UR + r"\.ff\."),
        ("proj", UR + r"\.proj_(in|out)\."),
        ("res_conv", UR + r"\.(in|out)_layers\."),
        ("res_emb", UR + r"\.emb_layers\."),
        ("res_skip", UR + r"\.skip_connection\."),
        ("resample", UR + r"\.(op|conv)\.(weight|bias)$"),
        ("t_norm", UR + r"\.(norm\d?)\."),  # transformer norms (1-D, never quantized)
    ],
}
DEFAULT_PARTITIONS = ("component", "unet_block", "unet_role")


# --------------------------------------------------------------------------
# groups
# --------------------------------------------------------------------------


def eligible(t: TensorInfo) -> bool:
    """Whether quantize() may quantize this tensor (it may still decline on NaN/Inf)."""
    return t.dtype in ("F16", "F32") and len(t.shape) >= 2 and math.prod(t.shape) >= MIN_NUMEL


def parse_custom(specs: list[str]) -> list[tuple[str, str]]:
    groups = []
    for spec in specs:
        name, sep, pattern = spec.partition("=")
        if not sep or not name or not pattern:
            sys.exit(f"--group must be NAME=REGEX, got {spec!r}")
        re.compile(pattern)
        groups.append((name, pattern))
    return groups


def partitions_from_args(a) -> dict[str, list[tuple[str, str]]]:
    parts = {p: PARTITIONS[p] for p in a.partitions}
    if a.group:
        parts["custom"] = parse_custom(a.group)
    return parts


def assign(names: list[str], groups: list[tuple[str, str]]) -> dict[str, list[str]]:
    """Group name -> tensor names; tensors matching no group go to "(other)"."""
    compiled = [(g, re.compile(p)) for g, p in groups]
    out: dict[str, list[str]] = {g: [] for g, _ in groups}
    out["(other)"] = []
    for n in names:
        for g, rx in compiled:
            if rx.search(n):
                out[g].append(n)
                break
        else:
            out["(other)"].append(n)
    return out


def cmd_groups(a):
    with SafetensorsFile(a.target) as tf:
        tensors = tf.tensors
    sizes = load_sizes(required=False)
    names = sorted(tensors)
    for part, groups in partitions_from_args(a).items():
        print(f"\n## {part}\n")
        hdr = "| group | tensors | eligible | MiB | eligible MiB |"
        sep = "|---|---|---|---|---|"
        if sizes:
            hdr += " changed eligible | lossless MiB |"
            sep += "---|---|"
        print(hdr)
        print(sep)
        for g, members in assign(names, groups).items():
            if not members:
                continue
            el = [n for n in members if eligible(tensors[n])]
            row = (
                f"| {g} | {len(members)} | {len(el)} | "
                f"{sum(tensors[n].nbytes for n in members) / 2**20:.1f} | "
                f"{sum(tensors[n].nbytes for n in el) / 2**20:.1f} |"
            )
            if sizes:
                st = sizes["tensors"]
                ch = [n for n in el if st[n]["changed"]]
                row += f" {len(ch)} | {sum(st[n]['lossless'] for n in members) / 2**20:.1f} |"
            print(row)


# --------------------------------------------------------------------------
# sizes
# --------------------------------------------------------------------------


def load_sizes(required: bool = True) -> dict | None:
    if not SIZES_PATH.exists():
        if required:
            sys.exit(f"{SIZES_PATH} not found; run the sizes subcommand first")
        return None
    return json.loads(SIZES_PATH.read_text(encoding="utf-8"))


def cmd_sizes(a):
    s_list = sorted(set(a.s))
    t0 = time.perf_counter()
    with SafetensorsFile(a.base) as bf, SafetensorsFile(a.target) as tf:

        def measure(t: TensorInfo) -> tuple[str, dict]:
            data = tf.read(t)
            rec: dict = {"dtype": t.dtype, "shape": list(t.shape), "nbytes": t.nbytes,
                         "eligible": eligible(t)}
            b = bf.tensors.get(t.name)
            if b is None or b.dtype != t.dtype or b.shape != t.shape:
                n = len(encode_chunk(data, t.itemsize, a.level))
                rec.update(changed=True, raw=True, lossless=n, s={str(s): {"bytes": n} for s in s_list})
                return t.name, rec
            base_data = bf.read(b)
            if data == base_data:
                rec.update(changed=False, lossless=0, s={str(s): {"bytes": 0} for s in s_list})
                return t.name, rec
            payload = delta_encode(data, base_data, t.itemsize)
            rec.update(changed=True, lossless=len(encode_chunk(payload, t.itemsize, a.level)))
            per_s = {}
            for s in s_list:
                qz = quantize(data, base_data, t.dtype, t.shape, s, a.lossy_ref)
                if qz is None:  # stays lossless at every S
                    per_s[str(s)] = {"bytes": rec["lossless"]}
                    continue
                n = 0 if qz.rec == base_data else len(encode_chunk(qz.payload, qz.qbits // 8, a.level))
                per_s[str(s)] = {"bytes": n, "qbits": qz.qbits, "err_sq": qz.err_sq,
                                 "delta_sq": qz.delta_sq, "weight_sq": qz.weight_sq}
            rec["s"] = per_s
            return t.name, rec

        tensors = {}
        items = tf.tensors_by_offset()
        for i, (name, rec) in enumerate(ordered_map(measure, items, a.threads)):
            tensors[name] = rec
            if (i + 1) % 200 == 0 or i + 1 == len(items):
                print(f"  {i + 1}/{len(items)} tensors, {time.perf_counter() - t0:.0f}s", flush=True)
    SIZES_PATH.parent.mkdir(parents=True, exist_ok=True)
    SIZES_PATH.write_text(json.dumps({
        "base": str(a.base), "target": str(a.target), "level": a.level,
        "lossy_ref": a.lossy_ref, "s": s_list, "tensors": tensors,
    }), encoding="utf-8")
    total = {str(s): sum(r["s"][str(s)]["bytes"] for r in tensors.values()) for s in s_list}
    print(f"lossless: {sum(r['lossless'] for r in tensors.values()) / 2**30:.3f} GiB of payload")
    for s, n in total.items():
        print(f"S={s}: {n / 2**30:.3f} GiB of payload")
    print(f"wrote {SIZES_PATH}")


# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------


def variant_label(mode: str, s: float, part: str, group: str) -> str:
    return f"{mode}-{s:g}-{part}.{group}"


def plan_variants(a, sizes: dict) -> list[dict]:
    """Variants to render: one per non-empty group, plus "all" as calibration."""
    st = sizes["tensors"]
    names = sorted(st)
    quantizable = {n for n in names if st[n]["eligible"] and st[n]["changed"] and not st[n].get("raw")}
    variants = [{"label": f"all-{a.s:g}", "part": "all", "group": "all",
                 "quantized": sorted(quantizable), "group_tensors": sorted(quantizable)}]
    for part, groups in partitions_from_args(a).items():
        for g, members in assign(names, groups).items():
            members_q = quantizable.intersection(members)
            if not members_q or g == "(other)":
                continue
            if a.only_groups and f"{part}.{g}" not in a.only_groups and g not in a.only_groups:
                continue
            q = members_q if a.mode == "only" else quantizable - members_q
            variants.append({"label": variant_label(a.mode, a.s, part, g), "part": part, "group": g,
                             "quantized": sorted(q), "group_tensors": sorted(members_q)})
    return variants


def build_checkpoint(base: Path, target: Path, out: Path, quantized: set[str], s: float,
                     ref: str, threads: int | None) -> dict:
    """Write ``target`` with the tensors in ``quantized`` replaced by their lossy restoration."""
    stats = {"quantized": 0, "declined": 0, "err_sq": 0.0, "delta_sq": 0.0, "weight_sq": 0.0}
    tmp = out.with_suffix(".safetensors.part")
    with SafetensorsFile(base) as bf, SafetensorsFile(target) as tf:
        tf.check_contiguous()

        def encode(t: TensorInfo):
            data = tf.read(t)
            if t.name not in quantized:
                return data, None
            b = bf.tensors[t.name]
            qz = quantize(data, bf.read(b), t.dtype, t.shape, s, ref)
            if qz is None:
                return data, False
            return qz.rec, (qz.err_sq, qz.delta_sq, qz.weight_sq)

        with open(tmp, "wb") as f:
            f.write(tf.prefix())
            for data, dist in ordered_map(encode, tf.tensors_by_offset(), threads):
                f.write(data)
                if dist is False:
                    stats["declined"] += 1
                elif dist is not None:
                    stats["quantized"] += 1
                    for k, v in zip(("err_sq", "delta_sq", "weight_sq"), dist):
                        stats[k] += v
    tmp.replace(out)
    return stats


def unload_and_delete(a, path: Path) -> None:
    """Make ComfyUI drop the model, then delete its file (Windows keeps open files locked)."""
    for attempt in range(20):
        try:
            rv.http_json(a.host, a.port, "/free", {"free_memory": True, "unload_models": True})
        except OSError:
            pass
        time.sleep(3)
        try:
            path.unlink(missing_ok=True)
            return
        except PermissionError:
            if attempt == 19:
                raise


def rendered(out: Path, label: str, prompts: list[int], seeds: list[int]) -> bool:
    return all((out / label / f"{p}_{s}.png").exists() for p in prompts for s in seeds)


def cmd_run(a):
    sizes = load_sizes()
    if Path(sizes["target"]).resolve() != Path(a.target).resolve():
        sys.exit(f"{SIZES_PATH} was made for {sizes['target']}, not {a.target}")
    variants = plan_variants(a, sizes)
    prompts = a.prompts if a.prompts is not None else list(range(len(rv.PROMPTS)))
    seeds = a.seeds or rv.SEEDS
    out = Path(a.out)
    todo = [v for v in variants if not rendered(out, v["label"], prompts, seeds)]
    n_img = len(prompts) * len(seeds)
    print(f"{len(variants)} variants, {len(todo)} to render, {n_img} images each "
          f"(~{len(todo) * (n_img * 26 + 60) / 3600:.1f} h at 26 s/image)")
    for v in variants:
        print(f"  {v['label']}: {len(v['quantized'])} tensors quantized")
    if a.dry_run:
        return
    rv.wait_ready(a.host, a.port, timeout=30)
    rv.CKPT_DIR.mkdir(parents=True, exist_ok=True)

    def render(label: str, ckpt_name: str, warmup: bool):
        rv.cmd_render(Namespace(host=a.host, port=a.port, ckpts=[f"{label}={ckpt_name}"],
                                out=str(out), prompts=prompts, seeds=seeds, no_warmup=not warmup))

    warmup = True
    if not rendered(out, REF_LABEL, prompts, seeds):
        render(REF_LABEL, a.target_ckpt, warmup)
        warmup = False

    for v in todo:
        ckpt = rv.CKPT_DIR / f"ablate_{v['label']}.safetensors"
        t0 = time.perf_counter()
        stats = build_checkpoint(Path(a.base), Path(a.target), ckpt, set(v["quantized"]),
                                 a.s, sizes["lossy_ref"], a.threads)
        print(f"[{v['label']}] built in {time.perf_counter() - t0:.0f}s: {stats['quantized']} quantized, "
              f"{stats['declined']} declined", flush=True)
        try:
            render(v["label"], ckpt.name, warmup)
            warmup = False
        finally:
            unload_and_delete(a, ckpt)
        rec = {k: v[k] for k in ("label", "part", "group", "group_tensors")}
        rec.update(mode=a.mode if v["part"] != "all" else "all", s=a.s, **stats)
        with open(VARIANTS_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------


def image_stats(out: Path, label: str, cache: dict) -> dict | None:
    if label in cache:
        return cache[label]
    refs = sorted((out / REF_LABEL).glob("*.png"))
    rows = [rv.pair_metrics(out / label / r.name, r) for r in refs if (out / label / r.name).exists()]
    if not rows:
        return None
    mse = float(np.mean([r["mse"] for r in rows]))
    res = {"n": len(rows), "mse": mse, "psnr": rv.psnr_from_mse(mse),
           "ssim": float(np.mean([r["ssim"] for r in rows])),
           "mse_down8": float(np.mean([r["mse_down8"] for r in rows]))}
    cache[label] = res
    return res


def group_bytes(st: dict, names: list[str], s: float | None) -> int:
    if s is None:
        return sum(st[n]["lossless"] for n in names)
    return sum(st[n]["s"][str(s)]["bytes"] for n in names)


def cmd_report(a):
    sizes = load_sizes()
    st = sizes["tensors"]
    if not VARIANTS_PATH.exists():
        sys.exit(f"{VARIANTS_PATH} not found; nothing rendered yet")
    variants: dict[str, dict] = {}
    for line in VARIANTS_PATH.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        variants[rec["label"]] = rec  # a later run of the same label wins
    out = Path(a.out)
    cache: dict = {}
    s_cols = [s for s in sizes["s"]]
    mib = 2**20

    lines = [
        f"Reference: renders of the exact target (`{REF_LABEL}`). Image MSE is on 0-255 luma, "
        "mean over all prompt/seed pairs.",
        "",
        "- `only`: just this group is quantized at the probe S; `except`: everything but this group is.",
        "- `group MiB` columns: compressed payload of the group's quantizable tensors, "
        "lossless and at each S measured by `sizes`.",
        "- `saved`: lossless minus probe-S bytes of the group.",
        "- `MSE/GiB`: image MSE per GiB saved (`only`), or MSE removed per GiB spent on keeping "
        "the group lossless (`except`, relative to `all`). Higher = more sensitive per byte.",
        "- `δerr`: RMS weight error relative to the delta, over the group's quantized tensors.",
        "",
        "| variant | tensors | group MiB lossless | "
        + " | ".join(f"S={s:g}" for s in s_cols)
        + " | saved MiB | image MSE | PSNR dB | SSIM | MSE/GiB | δerr |",
        "|---|---|---|" + "---|" * len(s_cols) + "---|---|---|---|---|---|",
    ]
    all_mse = {}
    for label, v in variants.items():
        if v["mode"] == "all":
            res = image_stats(out, label, cache)
            if res:
                all_mse[v["s"]] = res["mse"]
    rows = sorted(variants.values(), key=lambda v: (v["mode"] != "all", v["part"], v["group"]))
    only_sum: dict[float, float] = {}
    for v in rows:
        res = image_stats(out, v["label"], cache)
        if res is None:
            continue
        names = v["group_tensors"]
        s = v["s"]
        lossless = group_bytes(st, names, None)
        probe = group_bytes(st, names, s) if str(s) in st[names[0]]["s"] else None
        saved = None if probe is None else lossless - probe
        per_gib = "-"
        if saved:
            if v["mode"] in ("only", "all"):
                per_gib = f"{res['mse'] / (saved / 2**30):.2f}"
            elif v["mode"] == "except" and s in all_mse:
                per_gib = f"{(all_mse[s] - res['mse']) / (saved / 2**30):.2f}"
        if v["mode"] == "only" and v["part"] == a.additivity:
            only_sum[s] = only_sum.get(s, 0.0) + res["mse"]
        derr = math.sqrt(v["err_sq"] / v["delta_sq"]) if v["delta_sq"] else 0.0
        size_cols = " | ".join(f"{group_bytes(st, names, c) / mib:.0f}" for c in s_cols)
        lines.append(
            f"| {v['label']} | {len(names)} | {lossless / mib:.0f} | {size_cols} | "
            f"{'-' if saved is None else f'{saved / mib:.0f}'} | {res['mse']:.2f} | {res['psnr']:.2f} | "
            f"{res['ssim']:.4f} | {per_gib} | {derr:.3f} |"
        )
    if only_sum:
        lines += ["", f"Additivity check (partition `{a.additivity}`): sum of `only` MSEs vs `all` MSE"]
        for s, total in only_sum.items():
            lines.append(f"- S={s:g}: sum {total:.2f}, all {all_mse.get(s, float('nan')):.2f}")
    md = "\n".join(lines) + "\n"
    REPORT_PATH.write_text(md, encoding="utf-8")
    print(md)
    print(f"wrote {REPORT_PATH}")


# --------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default=rv.DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=rv.DEFAULT_PORT)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_groups(p):
        p.add_argument("--partitions", nargs="+", choices=list(PARTITIONS), default=list(DEFAULT_PARTITIONS))
        p.add_argument("--group", action="append", default=[], metavar="NAME=REGEX",
                       help="extra group for a 'custom' partition (repeatable)")

    def add_threads(p):
        p.add_argument("-t", "--threads", type=int, help="default: CPU count")

    g = sub.add_parser("groups", help="list groups (reads headers only)")
    g.add_argument("target")
    add_groups(g)
    g.set_defaults(func=cmd_groups)

    s = sub.add_parser("sizes", help="per-tensor compressed sizes at several S")
    s.add_argument("base")
    s.add_argument("target")
    s.add_argument("--s", type=float, nargs="+", default=list(DEFAULT_SIZES_S))
    s.add_argument("--lossy-ref", choices=("delta", "weight"), default="delta")
    s.add_argument("-l", "--level", type=int, default=DEFAULT_LEVEL)
    add_threads(s)
    s.set_defaults(func=cmd_sizes)

    r = sub.add_parser("run", help="build, render and delete each ablated checkpoint")
    r.add_argument("base")
    r.add_argument("target")
    r.add_argument("--target-ckpt", required=True,
                   help="name under which ComfyUI sees the target, for the reference renders")
    r.add_argument("--mode", choices=("only", "except"), default="only")
    r.add_argument("--s", type=float, default=DEFAULT_PROBE_S, help="probe step scale")
    r.add_argument("--only-groups", nargs="+", metavar="PART.GROUP",
                   help="render just these groups (e.g. unet_role.ff or ff)")
    r.add_argument("--out", default=str(rv.DEFAULT_OUT))
    r.add_argument("--prompts", type=int, nargs="*", help="prompt indices (default all)")
    r.add_argument("--seeds", type=int, nargs="*", help=f"seeds (default {rv.SEEDS})")
    r.add_argument("--dry-run", action="store_true", help="list the variants and exit")
    add_groups(r)
    add_threads(r)
    r.set_defaults(func=cmd_run)

    p = sub.add_parser("report", help="table of group sizes vs image error")
    p.add_argument("--out", default=str(rv.DEFAULT_OUT))
    p.add_argument("--additivity", default="component",
                   help="partition whose 'only' MSEs are summed and compared with 'all'")
    p.set_defaults(func=cmd_report)

    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
