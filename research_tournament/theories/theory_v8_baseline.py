"""Theory A: Canonical V8 Peel-Hardened baseline converter (unified with vendor.py.converters)."""
from __future__ import annotations

from vendor.py.converters import V8PeelHardenedConverter


class V8BaselineTheory(V8PeelHardenedConverter):
    """Canonical V8 peel-hardened baseline converter implementing ConverterBackend.decompose()."""
