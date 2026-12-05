"""Content-addressed identity for processed experimental corpora."""

from __future__ import annotations

import hashlib
import json
from typing import Mapping

import numpy as np


def corpus_fingerprint(corpus: Mapping, meta: Mapping) -> str:
    """SHA-256 over every stored corpus array and metadata, independent of dict order."""
    digest = hashlib.sha256()
    clean_meta = {key: value for key, value in meta.items() if key != "fingerprint"}
    meta_bytes = json.dumps(
        clean_meta, sort_keys=True, separators=(",", ":"), default=str, allow_nan=True
    ).encode("utf-8")
    digest.update(b"nadip-corpus-meta-v1\0")
    digest.update(meta_bytes)

    for key in sorted(corpus):
        array = np.asarray(corpus[key])
        digest.update(b"\0array\0")
        digest.update(str(key).encode("utf-8"))
        digest.update(b"\0")
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(b"\0")
        digest.update(json.dumps(array.shape).encode("ascii"))
        digest.update(b"\0")

        if array.dtype.hasobject:
            payload = json.dumps(
                array.tolist(), sort_keys=True, separators=(",", ":"),
                default=str, allow_nan=True,
            ).encode("utf-8")
            digest.update(payload)
        else:
            contiguous = np.ascontiguousarray(array)
            byte_view = memoryview(contiguous).cast("B")
            chunk_size = 8 * 1024 * 1024
            for offset in range(0, len(byte_view), chunk_size):
                digest.update(byte_view[offset:offset + chunk_size])

    return digest.hexdigest()
