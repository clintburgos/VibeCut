"""Cardstock Studio QA gate and Cricut Joy Xtra WASM certification package."""
from qa.wasm_runner import run_wasm_single

__all__ = ["run_wasm_single", "certify_bundle_10point"]


def __getattr__(name: str):
    if name == "certify_bundle_10point":
        from qa.gate import certify_bundle_10point

        return certify_bundle_10point
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
