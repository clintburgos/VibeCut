"""Theory D: Canonical Chroma Focal Lock converter (unified with vendor.py.converters)."""
from __future__ import annotations

from vendor.py.converters import ChromaFocalLockConverter


class ChromaFocalLockTheory(ChromaFocalLockConverter):
    """Canonical chroma-focal-lock converter implementing ConverterBackend.decompose()."""
