from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from UnityPy.helpers.TypeTreeNode import (
    TypeTreeNode,
    TypeTreeNodeInfo,
    TypeTreeNodeInfoHandler,
)

_PATCH_APPLIED = False
_UNTAR_SUFFIX_RE = re.compile(r"_untar_\d+$", re.IGNORECASE)

COMPRESSION_FORMAT_NAMES = {
    0: "PCM",
    1: "Vorbis",
    2: "ADPCM",
    3: "MP3",
    4: "VAG",
    5: "HEVAG",
    6: "XMA",
    7: "AAC",
    8: "GCADPCM",
    9: "ATRAC9",
}


def apply_unity6000_5_mhtt_patch() -> None:
    """In-memory monkeypatch fixing UnityPy 1.26.2 SerializedFile v23 mhtt parsing."""
    global _PATCH_APPLIED
    if _PATCH_APPLIED:
        return

    @classmethod
    def _patched_from_reader(cls: type[TypeTreeNodeInfoHandler], reader: Any) -> TypeTreeNodeInfoHandler:
        h = reader.read_bytes(16)
        serialized_size = reader.read_u_int()
        if serialized_size >= 8:
            start_pos = reader.Position
            magic = reader.read_bytes(4)
            if magic != b"mhtt":
                raise ValueError(f"Invalid type tree blob magic: {magic!r}")
            version = reader.read_int()
            node = TypeTreeNode.parse_blob(reader, version)
            remaining = (start_pos + serialized_size) - reader.Position
            if remaining >= 4:
                ref_hash_count = reader.read_u_int()
                ref_hashes = [reader.read_bytes(16) for _ in range(ref_hash_count)]
            else:
                ref_hashes = []
            if reader.Position != start_pos + serialized_size:
                raise ValueError(
                    f"mhtt size mismatch: consumed {reader.Position - start_pos}, expected {serialized_size}"
                )
            return cls(h, TypeTreeNodeInfo(version, node, ref_hashes))
        return cls(h, None)

    TypeTreeNodeInfoHandler.from_reader = _patched_from_reader  # type: ignore[method-assign]
    _PATCH_APPLIED = True
