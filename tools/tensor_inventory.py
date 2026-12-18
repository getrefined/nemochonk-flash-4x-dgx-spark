#!/usr/bin/env python3
"""Tensor inventory of a sharded safetensors checkpoint on Hugging Face.

Reads only the safetensors headers (HTTP range requests, about 9 MB for
Mistral 5 Flash), not the weights, then groups tensors by name pattern and
prints bytes, element counts, dtypes and shapes.

    python3 tools/tensor_inventory.py mistralai/NemoChonk-Flash-422B-A24B-Preview

Optional second argument: a revision (default "main").
"""

import collections
import json
import re
import struct
import sys
import urllib.request

UA = "generic-client/1.0"
GIB = 2**30


def fetch(url: str, first: int | None = None, last: int | None = None) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": UA})
    if first is not None:
        request.add_header("Range", f"bytes={first}-{last}")
    with urllib.request.urlopen(request) as response:
        return response.read()


def shard_names(repo: str, revision: str) -> list[str]:
    tree = json.loads(
        fetch(f"https://huggingface.co/api/models/{repo}/tree/{revision}?recursive=1")
    )
    return sorted(e["path"] for e in tree if e["path"].endswith(".safetensors"))


def read_header(repo: str, revision: str, name: str) -> dict:
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
    (length,) = struct.unpack("<Q", fetch(url, 0, 7))
    return json.loads(fetch(url, 8, 8 + length - 1))


def pattern(name: str) -> str:
    name = re.sub(r"\.\d+\.", ".N.", name)
    return re.sub(r"experts\.\d+", "experts.K", name)


def main() -> None:
    repo = sys.argv[1]
    revision = sys.argv[2] if len(sys.argv) > 2 else "main"
    groups: dict[str, list] = collections.defaultdict(lambda: [0, 0, 0, "", []])
    for name in shard_names(repo, revision):
        for tensor, meta in read_header(repo, revision, name).items():
            if tensor == "__metadata__":
                continue
            start, end = meta["data_offsets"]
            elements = 1
            for dim in meta["shape"]:
                elements *= dim
            group = groups[pattern(tensor)]
            group[0] += 1
            group[1] += end - start
            group[2] += elements
            group[3] = meta["dtype"]
            group[4] = meta["shape"]
    total = sum(g[1] for g in groups.values())
    print(f"{repo}@{revision}: {sum(g[0] for g in groups.values())} tensors, "
          f"{total / GIB:.2f} GiB")
    for name, (count, size, elements, dtype, shape) in sorted(
        groups.items(), key=lambda item: -item[1][1]
    ):
        print(f"{size / GIB:9.3f} GiB  n={count:6d}  {elements / 1e9:8.3f}B  "
              f"{dtype:5s} {shape}  {name}")


if __name__ == "__main__":
    main()
