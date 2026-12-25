"""Competing and historical image-to-cardstock converter theories implementing contracts.ConverterBackend."""
from .theory_v8_baseline import V8BaselineTheory
from .theory_chroma_focal_lock import ChromaFocalLockTheory
from .theory_ornate_interior import OrnateInteriorTheory
from .theory_object_first_saliency import ObjectFirstSaliencyTheory
from .theory_contour_offset_depth import ContourOffsetDepthTheory
from .theory_ornate_mandala_backdrop import OrnateMandalaBackdropTheory

__all__ = [
    "V8BaselineTheory",
    "ChromaFocalLockTheory",
    "OrnateInteriorTheory",
    "ObjectFirstSaliencyTheory",
    "ContourOffsetDepthTheory",
    "OrnateMandalaBackdropTheory",
]
