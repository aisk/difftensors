from .core import DiffStats, apply_diff, create_diff
from .errors import DifftensorsError, IntegrityError, ParentMismatchError, ParentNotFoundError
from .format import DEFAULT_LEVEL, SUFFIX
from .hashing import HashCache, Identity
from .loader import load_file, resolve_chain, safe_open
from .nodes import ChainLink

__all__ = [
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
    add_search(p_diff)

    p_apply = sub.add_parser("apply", help="restore the full safetensors file from a diff")
    p_apply.add_argument("diff")
    p_apply.add_argument("-o", "--output", help="default: diff with .safetensors suffix")
    p_apply.add_argument("-b", "--base", help="parent file, instead of searching for it")
    add_search(p_apply)

    p_chain = sub.add_parser("chain", help="show the files a model is built from")
    p_chain.add_argument("file")
    add_search(p_chain)

    args = parser.parse_args(argv)
    if args.command == "diff":
        stats = create_diff(
            args.base,
            args.target,
            args.output,
            level=args.level,
            search_paths=args.search_path,
        )
        ratio = stats.diff_size / stats.target_size if stats.target_size else 0
        print(f"tensors: {stats.same} same, {stats.xor} xor, {stats.raw} raw")
        print(
            f"size: {_fmt_size(stats.target_size)} -> {_fmt_size(stats.diff_size)} ({ratio:.1%})"
        )
    elif args.command == "apply":
        output = apply_diff(
            args.diff, args.output, base=args.base, search_paths=args.search_path
        )
        print(f"restored {output} (sha256 verified)")
    else:
        for link in resolve_chain(args.file, search_paths=args.search_path):
            match = f"  [matched by {link.match}]" if link.match else ""
            print(f"{link.path}{match}")
