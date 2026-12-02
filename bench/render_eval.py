"""Image-evaluation harness: render fixed prompts/seeds with several SDXL
checkpoints through a local ComfyUI server and measure how different the
images are.

Subcommands:
  serve start|stop|status   start/stop a background ComfyUI server
  render                    render prompts x seeds for a list of checkpoints
  metrics                   PSNR / SSIM / downsampled PSNR vs a reference
  grid                      side-by-side + amplified-diff images for README

Only stdlib + numpy + PIL are required (run with the ComfyUI venv python).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Renders, logs and the checkpoints ComfyUI should see live here, outside the repo.
WORK = Path(os.environ.get("DIFFTENSORS_BENCH_WORK", Path.home() / "difftensors-bench"))
CKPT_DIR = WORK / "ckpts"
# Default: a ComfyUI checkout next to this repository.
COMFY_DIR = Path(os.environ.get("COMFYUI_DIR", Path(__file__).resolve().parents[2] / "ComfyUI"))
COMFY_PY = COMFY_DIR / ".venv" / "Scripts" / "python.exe"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8199
DEFAULT_OUT = WORK / "renders"

QUALITY = "masterpiece, best quality, amazing quality, very aesthetic, absurdres, "
PROMPTS = [
    # 0: close-up face
    QUALITY + "1girl, solo, close-up, portrait, face focus, looking at viewer, "
    "detailed eyes, blue eyes, long eyelashes, silver hair, light smile, "
    "hair ornament, soft lighting, bokeh background",
    # 1: full body with visible hands/fingers
    QUALITY + "1girl, solo, full body, standing, school uniform, pleated skirt, "
    "both hands up, spread fingers, waving, detailed hands, five fingers, "
    "white background, simple background, sneakers",
    # 2: detailed background / scenery
    QUALITY + "scenery, no humans, fantasy city, cliffside town, waterfall, "
    "stone bridge, lanterns, lush trees, clouds, blue sky, sunlight, "
    "detailed background, wide shot, depth of field",
    # 3: multiple characters
    QUALITY + "3girls, multiple girls, sitting together, cafe, table, "
    "holding cup, different hairstyles, red hair, black hair, blonde hair, "
    "laughing, upper body, indoors, window",
    # 4: non-human subject (mecha)
    QUALITY + "no humans, mecha, robot, giant robot, mechanical details, "
    "white and red armor, glowing eyes, standing in hangar, dynamic angle, "
    "science fiction, cables, sparks",
    # 5: small text / patterns on clothing
    QUALITY + "1girl, solo, cowboy shot, hoodie, clothes writing, english text, "
    "plaid skirt, checkered pattern, polka dot, striped thighhighs, "
    "patterned clothes, badge, street, daytime",
    # 6: dark / low-key lighting
    QUALITY + "1boy, solo, dark, night, low key lighting, candlelight, "
    "dimly lit room, rim light, shadows, upper body, black coat, "
    "holding candle, chiaroscuro, dark background",
    # 7: flat-color simple style
    QUALITY + "1girl, solo, flat color, no lineart, simple shading, minimalism, "
    "limited palette, pastel colors, upper body, short hair, cat ears, "
    "smile, simple background, yellow background",
]
NEGATIVE = (
    "lowres, worst quality, low quality, bad quality, bad anatomy, bad hands, "
    "missing fingers, extra fingers, extra digits, fewer digits, cropped, "
    "jpeg artifacts, signature, watermark, username, artist name, blurry, "
    "text error, error, normal quality, sketch, censored, nsfw"
)
SEEDS = [1, 2]

SAMPLER = dict(steps=28, cfg=6.0, sampler_name="euler", scheduler="normal", denoise=1.0)
SIZE = 1024


# --------------------------------------------------------------------------
# HTTP helpers
# --------------------------------------------------------------------------

def _url(host: str, port: int, path: str) -> str:
    return f"http://{host}:{port}{path}"


def http_json(host, port, path, payload=None, timeout=30):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(_url(host, port, path), data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read()
    return json.loads(body) if body else None


def http_bytes(host, port, path, timeout=60) -> bytes:
    with urllib.request.urlopen(_url(host, port, path), timeout=timeout) as r:
        return r.read()


def wait_ready(host, port, timeout=600) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            return http_json(host, port, "/system_stats", timeout=5)
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
            time.sleep(2)
    raise TimeoutError(f"ComfyUI not ready on {host}:{port} after {timeout}s")


# --------------------------------------------------------------------------
# serve
# --------------------------------------------------------------------------

def cmd_serve(a):
    WORK.mkdir(parents=True, exist_ok=True)
    pidfile = WORK / f"comfyui_{a.port}.pid"
    if a.action == "status":
        try:
            s = http_json(a.host, a.port, "/system_stats", timeout=5)
            print(json.dumps(s["system"], indent=1))
        except Exception as e:  # noqa: BLE001
            print(f"not reachable: {e}")
        return
    if a.action == "stop":
        if not pidfile.exists():
            print("no pidfile; nothing to stop")
            return
        pid = int(pidfile.read_text())
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], check=False)
        pidfile.unlink()
        print(f"stopped pid {pid}")
        return
    # start
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    # Extra checkpoint folder; ComfyUI still loads its own extra_model_paths.yaml first.
    paths_cfg = WORK / "extra_model_paths.yaml"
    paths_cfg.write_text(
        f"bench_ckpts:\n    base_path: {WORK.as_posix()}/\n    checkpoints: ckpts/\n",
        encoding="utf-8",
    )
    log = open(WORK / f"comfyui_{a.port}.log", "ab")
    cmd = [
        str(COMFY_PY), "-u", str(COMFY_DIR / "main.py"),
        "--listen", a.host, "--port", str(a.port),
        "--extra-model-paths-config", str(paths_cfg),
        "--output-directory", str(WORK / "comfy_output"),
        "--disable-auto-launch",
        # Required on this ROCm/Windows setup: with dynamic VRAM / async
        # offload the GPU hits hipErrorLaunchFailure right after sampling.
        "--disable-dynamic-vram", "--disable-async-offload",
    ] + a.extra
    flags = 0
    if os.name == "nt":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
    p = subprocess.Popen(cmd, cwd=str(COMFY_DIR), stdout=log, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, creationflags=flags)
    pidfile.write_text(str(p.pid))
    print(f"started pid {p.pid}; log {WORK / f'comfyui_{a.port}.log'}")
    s = wait_ready(a.host, a.port)
    print("ready:", s["devices"][0]["name"] if s.get("devices") else s)


# --------------------------------------------------------------------------
# render
# --------------------------------------------------------------------------

def build_workflow(ckpt: str, prompt: str, seed: int, prefix: str) -> dict:
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": NEGATIVE, "clip": ["1", 1]}},
        "4": {"class_type": "EmptyLatentImage",
              "inputs": {"width": SIZE, "height": SIZE, "batch_size": 1}},
        "5": {"class_type": "KSampler", "inputs": {
            "model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0],
            "latent_image": ["4", 0], "seed": seed, **SAMPLER}},
        "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
        "7": {"class_type": "SaveImage", "inputs": {"images": ["6", 0], "filename_prefix": prefix}},
    }


def parse_ckpt_spec(spec: str) -> tuple[str, str]:
    """'label=ckpt_name' or 'ckpt_name' (label = file stem)."""
    if "=" in spec:
        label, name = spec.split("=", 1)
    else:
        name = spec
        label = Path(spec.replace("\\", "/")).stem
    return label, name


def run_one(host, port, wf, client_id, timeout=1800) -> tuple[dict, list[str]]:
    r = http_json(host, port, "/prompt", {"prompt": wf, "client_id": client_id})
    pid = r["prompt_id"]
    t0 = time.time()
    while time.time() - t0 < timeout:
        h = http_json(host, port, f"/history/{pid}")
        if h and pid in h:
            entry = h[pid]
            st = entry.get("status", {})
            if st.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI error: {json.dumps(st.get('messages'))[:2000]}")
            if st.get("completed"):
                cached = []
                for name, data in st.get("messages", []):
                    if name == "execution_cached":
                        cached += data.get("nodes", [])
                return entry, cached
        time.sleep(0.5)
    raise TimeoutError(f"prompt {pid} not done after {timeout}s")


def cmd_render(a):
    host, port = a.host, a.port
    wait_ready(host, port, timeout=30)
    known = set(http_json(host, port, "/models/checkpoints"))
    specs = [parse_ckpt_spec(s) for s in a.ckpts]
    for label, name in specs:
        if name not in known:
            sys.exit(f"checkpoint not visible to ComfyUI: {name!r}\nknown: {sorted(known)}")
    prompt_ids = a.prompts if a.prompts is not None else list(range(len(PROMPTS)))
    seeds = a.seeds or SEEDS
    out = Path(a.out)
    client_id = uuid.uuid4().hex
    timing_path = out / "timings.jsonl"
    out.mkdir(parents=True, exist_ok=True)
    run_tag = time.strftime("%Y%m%d-%H%M%S")
    warmup_pending = not a.no_warmup

    # One checkpoint at a time so each model is loaded once.
    for label, name in specs:
        todo = [(p, s) for p in prompt_ids for s in seeds
                if not (out / label / f"{p}_{s}.png").exists()]
        if not todo:
            print(f"[{label}] all {len(prompt_ids) * len(seeds)} images exist, skipping")
            continue
        (out / label).mkdir(parents=True, exist_ok=True)
        # Reset ComfyUI's execution cache so a re-render of the same checkpoint
        # (e.g. a run-to-run noise label) really re-samples.
        http_json(host, port, "/free", {"free_memory": True, "unload_models": True})
        time.sleep(3)
        print(f"[{label}] {name}: {len(todo)} images")
        if warmup_pending:
            # The first prompt after a ComfyUI process start was observed to be
            # non-deterministic on ROCm (differs from later identical runs), so
            # render one throwaway image first.
            t0 = time.time()
            run_one(host, port, build_workflow(name, PROMPTS[0], 0, f"warmup/{run_tag}"), client_id)
            print(f"  [warmup] {time.time() - t0:6.1f}s")
            warmup_pending = False
        for i, (p, s) in enumerate(todo):
            prefix = f"{label}/{p}_{s}_{run_tag}"
            wf = build_workflow(name, PROMPTS[p], s, prefix)
            t0 = time.time()
            entry, cached = run_one(host, port, wf, client_id)
            dt = time.time() - t0
            if "5" in cached:
                raise RuntimeError(f"KSampler result came from cache for {label} {p}_{s}")
            imgs = entry["outputs"]["7"]["images"]
            im = imgs[0]
            q = urllib.parse.urlencode({"filename": im["filename"], "subfolder": im["subfolder"],
                                        "type": im["type"]})
            png = http_bytes(host, port, f"/view?{q}")
            dst = out / label / f"{p}_{s}.png"
            tmp = dst.with_suffix(".png.part")
            tmp.write_bytes(png)
            tmp.replace(dst)
            rec = dict(label=label, ckpt=name, prompt=p, seed=s, seconds=round(dt, 2),
                       cached_nodes=cached, first_of_ckpt=(i == 0))
            with open(timing_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"  [{label}] {p}_{s} {dt:6.1f}s cached={cached}")


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------

def load_luma(path: Path) -> np.ndarray:
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64)
    return rgb @ np.array([0.299, 0.587, 0.114])  # BT.601 luma, 0..255


def _gauss_kernel(sigma=1.5, size=11) -> np.ndarray:
    x = np.arange(size) - size // 2
    k = np.exp(-(x ** 2) / (2 * sigma ** 2))
    return k / k.sum()


def _filt(img: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Separable 'valid' gaussian filter."""
    from numpy.lib.stride_tricks import sliding_window_view as sw
    t = sw(img, k.size, axis=1) @ k
    return (sw(t, k.size, axis=0) @ k)


def ssim(x: np.ndarray, y: np.ndarray, data_range=255.0) -> float:
    k = _gauss_kernel()
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    mx, my = _filt(x, k), _filt(y, k)
    sxx = _filt(x * x, k) - mx * mx
    syy = _filt(y * y, k) - my * my
    sxy = _filt(x * y, k) - mx * my
    m = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
    return float(m.mean())


def mse(x, y) -> float:
    return float(np.mean((x - y) ** 2))


def psnr_from_mse(m: float, data_range=255.0) -> float:
    return float("inf") if m == 0 else float(10 * np.log10(data_range ** 2 / m))


def _finite_mean(xs):
    xs = [x for x in xs if np.isfinite(x)]
    return float(np.mean(xs)) if xs else None


def box_down(x: np.ndarray, f=8) -> np.ndarray:
    h, w = (x.shape[0] // f) * f, (x.shape[1] // f) * f
    return x[:h, :w].reshape(h // f, f, w // f, f).mean(axis=(1, 3))


def pair_metrics(xp: Path, rp: Path) -> dict:
    x, r = load_luma(xp), load_luma(rp)
    m = mse(x, r)
    md = mse(box_down(x), box_down(r))
    return dict(mse=m, psnr=psnr_from_mse(m), ssim=ssim(x, r),
                mse_down8=md, psnr_down8=psnr_from_mse(md),
                identical=bool(np.array_equal(np.asarray(Image.open(xp)), np.asarray(Image.open(rp)))))


def cmd_metrics(a):
    out = Path(a.out)
    ref = a.ref
    labels = a.labels or sorted(d.name for d in out.iterdir()
                                if d.is_dir() and d.name not in (ref,) and any(d.glob("*.png")))
    if a.anchor not in labels:
        labels.append(a.anchor)
    ref_imgs = sorted((out / ref).glob("*.png"))
    results = {"ref": ref, "anchor": a.anchor, "per_image": {}, "summary": {}}
    for lab in labels:
        rows = {}
        for rp in ref_imgs:
            xp = out / lab / rp.name
            if xp.exists():
                rows[rp.stem] = pair_metrics(xp, rp)
        results["per_image"][lab] = rows
        if not rows:
            continue
        vals = list(rows.values())
        mean_mse = float(np.mean([v["mse"] for v in vals]))
        mean_mse_d = float(np.mean([v["mse_down8"] for v in vals]))
        results["summary"][lab] = dict(
            n=len(vals),
            identical=sum(v["identical"] for v in vals),
            # Mean PSNR over non-identical pairs only (identical pairs are inf).
            psnr=_finite_mean([v["psnr"] for v in vals]),
            ssim=float(np.mean([v["ssim"] for v in vals])),
            psnr_down8=_finite_mean([v["psnr_down8"] for v in vals]),
            mse=mean_mse, mse_down8=mean_mse_d,
            # PSNR of the mean MSE over all pairs (robust to identical pairs).
            psnr_of_mean_mse=psnr_from_mse(mean_mse),
            psnr_down8_of_mean_mse=psnr_from_mse(mean_mse_d),
        )
    base = results["summary"].get(a.anchor)
    for lab, s in results["summary"].items():
        if base:
            s["norm_1mssim"] = (1 - s["ssim"]) / (1 - base["ssim"]) if base["ssim"] < 1 else None
            s["norm_mse"] = s["mse"] / base["mse"] if base["mse"] > 0 else None
            s["norm_mse_down8"] = s["mse_down8"] / base["mse_down8"] if base["mse_down8"] > 0 else None
    def clean(o):  # strict JSON: inf (identical images) -> null
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, float) and not np.isfinite(o):
            return None
        return o
    (out / "metrics.json").write_text(json.dumps(clean(results), indent=1), encoding="utf-8")

    def f(v, fmt):
        return "-" if v is None else ("inf" if v == float("inf") else format(v, fmt))
    lines = [
        f"Reference: `{ref}`, anchor (=1.0 in normalized columns): `{a.anchor}`",
        "",
        "| checkpoint | n | identical | PSNR (Y) dB | PSNR(mean MSE) dB | SSIM (Y) | "
        "PSNR 8x-down dB | PSNR 8x-down(mean MSE) dB | (1-SSIM)/anchor | MSE/anchor | "
        "MSE 8x-down/anchor |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for lab, s in results["summary"].items():
        lines.append(
            f"| {lab} | {s['n']} | {s['identical']} | {f(s['psnr'], '.2f')} | "
            f"{f(s['psnr_of_mean_mse'], '.2f')} | {f(s['ssim'], '.5f')} | "
            f"{f(s['psnr_down8'], '.2f')} | {f(s['psnr_down8_of_mean_mse'], '.2f')} | "
            f"{f(s.get('norm_1mssim'), '.4f')} | {f(s.get('norm_mse'), '.4f')} | "
            f"{f(s.get('norm_mse_down8'), '.4f')} |")
    lines += ["", "PSNR (Y) / PSNR 8x-down: mean over non-identical pairs ('-' if all identical)."]
    md = "\n".join(lines) + "\n"
    (out / "metrics.md").write_text(md, encoding="utf-8")
    print(md)


# --------------------------------------------------------------------------
# grid
# --------------------------------------------------------------------------

def _font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _labeled_strip(tiles: list[Image.Image], labels: list[str], tile: int) -> Image.Image:
    bar = max(28, tile // 16)
    font = _font(int(bar * 0.65))
    W = tile * len(tiles)
    canvas = Image.new("RGB", (W, tile + bar), "white")
    d = ImageDraw.Draw(canvas)
    for i, (im, lab) in enumerate(zip(tiles, labels)):
        canvas.paste(im.resize((tile, tile), Image.LANCZOS), (i * tile, bar))
        tw = d.textlength(lab, font=font)
        d.text((i * tile + (tile - tw) / 2, bar * 0.15), lab, fill="black", font=font)
    return canvas


def _save(img: Image.Image, path: Path, quality: int):
    if path.suffix.lower() == ".webp":
        img.save(path, "WEBP", quality=quality, method=6)
    else:
        img.save(path, "JPEG", quality=quality, optimize=True, progressive=True)


def cmd_grid(a):
    out = Path(a.out)
    gdir = Path(a.grid_dir) if a.grid_dir else out / "grids"
    gdir.mkdir(parents=True, exist_ok=True)
    labels = [a.ref] + [l for l in a.labels if l != a.ref]
    for key in a.pairs:  # e.g. "0_1"
        paths = [out / l / f"{key}.png" for l in labels]
        present = [(l, p) for l, p in zip(labels, paths) if p.exists()]
        if not present:
            print(f"skip {key}: no images")
            continue
        ims = [Image.open(p).convert("RGB") for _, p in present]
        grid = _labeled_strip(ims, [l for l, _ in present], a.tile)
        gp = gdir / f"grid_{key}.{a.fmt}"
        _save(grid, gp, a.quality)
        ref = np.asarray(ims[0], dtype=np.int16)
        diffs, dlabels = [], []
        for (l, _), im in zip(present[1:], ims[1:]):
            d = np.clip(np.abs(np.asarray(im, dtype=np.int16) - ref) * a.amp, 0, 255).astype(np.uint8)
            diffs.append(Image.fromarray(d))
            dlabels.append(f"|{l} - {a.ref}| x{a.amp}")
        if diffs:
            dp = gdir / f"diff_{key}.{a.fmt}"
            _save(_labeled_strip(diffs, dlabels, a.tile), dp, a.quality)
            print(f"wrote {gp} and {dp}")
        else:
            print(f"wrote {gp}")


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="start/stop a background ComfyUI server")
    s.add_argument("action", choices=["start", "stop", "status"])
    s.add_argument("extra", nargs=argparse.REMAINDER, help="extra args passed to ComfyUI main.py")
    s.set_defaults(func=cmd_serve)

    r = sub.add_parser("render", help="render prompts x seeds per checkpoint")
    r.add_argument("ckpts", nargs="+", help="'label=ckpt_name' or 'ckpt_name'")
    r.add_argument("--out", default=str(DEFAULT_OUT))
    r.add_argument("--prompts", type=int, nargs="*", help="prompt indices (default all)")
    r.add_argument("--seeds", type=int, nargs="*", help=f"seeds (default {SEEDS})")
    r.add_argument("--no-warmup", action="store_true",
                   help="skip the throwaway first render (only safe if the server already ran a prompt)")
    r.set_defaults(func=cmd_render)

    m = sub.add_parser("metrics", help="compare labels against a reference label")
    m.add_argument("--out", default=str(DEFAULT_OUT))
    m.add_argument("--ref", required=True)
    m.add_argument("--anchor", required=True, help="label used as 1.0 in normalized columns")
    m.add_argument("labels", nargs="*", help="labels to compare (default: all dirs except ref)")
    m.set_defaults(func=cmd_metrics)

    g = sub.add_parser("grid", help="labeled side-by-side and amplified diff images")
    g.add_argument("--out", default=str(DEFAULT_OUT))
    g.add_argument("--ref", required=True)
    g.add_argument("--labels", nargs="+", required=True)
    g.add_argument("--pairs", nargs="+", required=True, help="e.g. 0_1 4_2 (prompt_seed)")
    g.add_argument("--grid-dir")
    g.add_argument("--tile", type=int, default=512)
    g.add_argument("--amp", type=int, default=8)
    g.add_argument("--fmt", choices=["jpg", "webp"], default="jpg")
    g.add_argument("--quality", type=int, default=85)
    g.set_defaults(func=cmd_grid)

    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
