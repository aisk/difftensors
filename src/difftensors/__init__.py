from .core import DEFAULT_LEVEL, DiffStats, apply_diff, create_diff

__all__ = ["DiffStats", "apply_diff", "create_diff", "main"]


def _fmt_size(n: int) -> str:
    size = float(n)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024 or unit == "GiB":
            return f"{size:.2f} {unit}"
        size /= 1024
    raise AssertionError


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(
        prog="difftensors", description="Lossless diffs between safetensors files."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_diff = sub.add_parser("diff", help="create a diff from base to target")
    p_diff.add_argument("base")
    p_diff.add_argument("target")
    p_diff.add_argument("-o", "--output", required=True)
    p_diff.add_argument("-l", "--level", type=int, default=DEFAULT_LEVEL, help="zstd level")

    p_apply = sub.add_parser("apply", help="rebuild target from base and a diff")
    p_apply.add_argument("base")
    p_apply.add_argument("diff")
    p_apply.add_argument("-o", "--output", required=True)

    args = parser.parse_args(argv)
    if args.command == "diff":
        stats = create_diff(args.base, args.target, args.output, level=args.level)
        ratio = stats.diff_size / stats.target_size if stats.target_size else 0
        print(f"tensors: {stats.same} same, {stats.xor} xor, {stats.raw} raw")
        print(
            f"size: {_fmt_size(stats.target_size)} -> {_fmt_size(stats.diff_size)} "
            f"({ratio:.1%})"
        )
    else:
        apply_diff(args.base, args.diff, args.output)
        print(f"restored {args.output} (sha256 verified)")
