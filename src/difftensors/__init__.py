from .core import DiffStats, apply_diff, create_diff
from .errors import DifftensorsError, IntegrityError, ParentMismatchError, ParentNotFoundError
from .format import DEFAULT_LEVEL, SUFFIX
from .hashing import HashCache, Identity
from .loader import load_file, resolve_chain, safe_open
from .nodes import ChainLink
from .quant import DEFAULT_LOSSY

__all__ = [
    "DEFAULT_LOSSY",
    "SUFFIX",
    "ChainLink",
    "DiffStats",
    "DifftensorsError",
    "HashCache",
    "Identity",
    "IntegrityError",
    "ParentMismatchError",
    "ParentNotFoundError",
    "apply_diff",
    "create_diff",
    "load_file",
    "main",
    "resolve_chain",
    "safe_open",
]


def _fmt_size(n: int) -> str:
    size = float(n)
    for unit in ("B", "KiB", "MiB"):
        if size < 1024:
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{size:.2f} GiB"


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(
        prog="difftensors", description="Lossless diffs between safetensors files."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_threads(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "-j", "--threads", type=int, default=None, help="worker threads (default: CPU count)"
        )

    def add_search(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "-s",
            "--search-path",
            action="append",
            default=[],
            help="directory to search for parent models (repeatable)",
        )

    p_diff = sub.add_parser("diff", help="create a diff from base to target")
    p_diff.add_argument("base")
    p_diff.add_argument("target")
    p_diff.add_argument("-o", "--output", help=f"default: target with {SUFFIX} suffix")
    p_diff.add_argument("-l", "--level", type=int, default=DEFAULT_LEVEL, help="zstd level")
    mode = p_diff.add_mutually_exclusive_group()
    mode.add_argument(
        "--lossy",
        type=float,
        default=DEFAULT_LOSSY,
        metavar="S",
        help="quantize deltas of large F16/F32 tensors with step S * rms "
        f"(default {DEFAULT_LOSSY}); the restored file is close to, but not identical to "
        "the target",
    )
    mode.add_argument(
        "--lossless",
        action="store_true",
        help="store exact deltas; the restored file is byte-identical to the target",
    )
    p_diff.add_argument(
        "--lossy-ref",
        choices=("delta", "weight"),
        default="delta",
        help="experimental: rms of the delta (default) or of the parent weights sets the step",
    )
    add_threads(p_diff)
    add_search(p_diff)

    p_apply = sub.add_parser("apply", help="restore the full safetensors file from a diff")
    p_apply.add_argument("diff")
    p_apply.add_argument("-o", "--output", help="default: diff with .safetensors suffix")
    p_apply.add_argument("-b", "--base", help="parent file, instead of searching for it")
    add_threads(p_apply)
    add_search(p_apply)

    p_chain = sub.add_parser("chain", help="show the files a model is built from")
    p_chain.add_argument("file")
    add_search(p_chain)

    args = parser.parse_args(argv)
    if args.command == "diff":
        lossy = None if args.lossless else args.lossy
        stats = create_diff(
            args.base,
            args.target,
            args.output,
            level=args.level,
            threads=args.threads,
            search_paths=args.search_path,
            lossy=lossy,
            lossy_ref=args.lossy_ref,
        )
        ratio = stats.diff_size / stats.target_size if stats.target_size else 0
        quant = f"{stats.quant} quant, " if lossy is not None else ""
        print(f"tensors: {stats.same} same, {stats.sub} sub, {quant}{stats.raw} raw")
        print(
            f"size: {_fmt_size(stats.target_size)} -> {_fmt_size(stats.diff_size)} ({ratio:.1%})"
        )
        if lossy is not None:
            print(
                f"lossy: delta error {stats.delta_error:.4f}, weight error {stats.weight_error:.3e}"
            )
            if stats.worst_name is not None:
                print(
                    f"worst tensor: {stats.worst_name} (delta error {stats.worst_delta_error:.4f})"
                )
    elif args.command == "apply":
        output = apply_diff(
            args.diff,
            args.output,
            base=args.base,
            threads=args.threads,
            search_paths=args.search_path,
        )
        print(f"restored {output} (sha256 verified)")
    else:
        for link in resolve_chain(args.file, search_paths=args.search_path):
            match = f"  [matched by {link.match}]" if link.match else ""
            print(f"{link.path}{match}")
