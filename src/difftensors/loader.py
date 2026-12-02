"""safetensors-like loading API that transparently restores diffs."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .convert import FRAMEWORKS, to_numpy, to_torch
from .errors import IntegrityError
from .hashing import HashCache
from .nodes import ChainLink, open_node
from .parallel import ordered_map


class safe_open:
    """Lazy access to a .safetensors or .difftensors file, mirroring ``safetensors.safe_open``.

    For a .difftensors file the parent chain is located automatically (same
    directory, ``search_paths``, then ``DIFFTENSORS_PATH``).
    """

    def __init__(
        self,
        filename: str | Path,
        framework: str = "pt",
        device: Any = "cpu",
        *,
        search_paths: Iterable[str | Path] | None = None,
        verify: bool = True,
        cache: HashCache | None = None,
    ) -> None:
        if framework not in FRAMEWORKS:
            raise ValueError(f"unsupported framework {framework!r}")
        self._framework = FRAMEWORKS[framework]
        self._device = device
        self._verify = verify
        self._node = open_node(
            filename, cache=cache or HashCache(), search_paths=search_paths
        )

    @property
    def chain(self) -> list[ChainLink]:
        """Files making up this model, from the root base to the opened file."""
        return self._node.chain()

    def keys(self) -> list[str]:
        return sorted(self._node.tensors)

    def offset_keys(self) -> list[str]:
        """Keys in storage order, which is the fastest order to read them in."""
        return [t.name for t in self._node.tensors_by_offset()]

    def metadata(self) -> dict[str, str] | None:
        return self._node.metadata

    def get_tensor(self, name: str) -> Any:
        info = self._node.tensors[name]
        data = self._node.read(name)
        if self._verify:
            expected = self._node.expected_sha256(name)
            if expected is not None and hashlib.sha256(data).hexdigest() != expected:
                raise IntegrityError(f"sha256 mismatch for tensor {name!r}")
        if self._framework == "np":
            return to_numpy(data, info)
        return to_torch(data, info, self._device)

    def close(self) -> None:
        self._node.close()

    def __enter__(self) -> safe_open:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def load_file(
    filename: str | Path,
    framework: str = "pt",
    device: Any = "cpu",
    *,
    search_paths: Iterable[str | Path] | None = None,
    verify: bool = True,
    threads: int | None = None,
    cache: HashCache | None = None,
) -> dict[str, Any]:
    """Load all tensors, like ``safetensors.torch.load_file``.

    Tensors are restored in parallel; ``threads`` defaults to the CPU count.
    """
    with safe_open(
        filename, framework, device, search_paths=search_paths, verify=verify, cache=cache
    ) as f:
        names = f.offset_keys()
        return dict(zip(names, ordered_map(f.get_tensor, names, threads)))


def resolve_chain(
    filename: str | Path,
    *,
    search_paths: Iterable[str | Path] | None = None,
    cache: HashCache | None = None,
) -> list[ChainLink]:
    """Files making up this model, from the root base to ``filename``."""
    with open_node(filename, cache=cache or HashCache(), search_paths=search_paths) as node:
        return node.chain()
