"""Theory C: Canonical Object-First Saliency converter (unified with vendor.py.converters)."""
from __future__ import annotations

from vendor.py.converters import ObjectFirstSaliencyConverter


class ObjectFirstSaliencyTheory(ObjectFirstSaliencyConverter):
    """Canonical object-first saliency converter implementing ConverterBackend.decompose()."""
