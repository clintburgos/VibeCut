"""AST and runtime coupling linter enforcing WYSIWID Concept purity and Nygard decoupling."""
import ast
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

_DEAD_VENDOR_MODULES = frozenset({
    "card_base_and_tabs",
    "diecut_stepped_crafts",
    "nl_prompt_to_spec",
    "photo_cardstock_v2",
    "qa_auto_remediator",
})

# Legacy debt ledger: the ONLY vendor modules still allowed function-local vendor imports.
# Every other vendor module (including any new one) must import vendor siblings at module top level.
_LOCAL_IMPORT_DEBT = frozenset({
    "cardstock_swatches.py",
    "cardstock_swatches_v2.py",
    "converters.py",
    "led_lightbox_v2.py",
    "organic_bridge_preserver.py",
    "organic_silhouette_extractor.py",
    "peel_integrity_hardener.py",
    "r19_certifier_v8.py",
    "stack_painter.py",
    "stack_painter_v5.py",
    "stack_painter_v6.py",
    "stack_painter_v7.py",
    "stack_painter_v8.py",
    "stepped_contour_relief.py",
})


def check_contracts_purity() -> list[str]:
    """Assert contracts.py remains 100% pure stdlib/typing with zero third-party, vendor, or sys.path coupling."""
    violations = []
    contracts_py = ROOT / "contracts.py"
    if not contracts_py.is_file():
        return ["contracts.py: missing canonical contracts module"]
    src = contracts_py.read_text(encoding="utf-8")
    if "sys.path" in src:
        violations.append("contracts.py: mutates/references sys.path")
    tree = ast.parse(src, filename=str(contracts_py))
    stdlib = set(sys.stdlib_module_names) | {"__future__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top not in stdlib:
                    violations.append(f"contracts.py: non-stdlib import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if getattr(node, "level", 0) > 0:
                violations.append(f"contracts.py: relative import (level={node.level})")
                continue
            top = (node.module or "").split(".")[0]
            if top not in stdlib:
                violations.append(f"contracts.py: non-stdlib from {node.module} import ...")
    return violations


def check_concept_purity() -> list[str]:
    """Assert zero cross-concept, sync, engine, server, web imports and zero sys.path mutations inside concepts/."""
    violations = []
    forbidden = ("concepts", "syncs", "engine", "server", "web")
    for py_file in sorted((ROOT / "concepts").glob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_file))
        if "sys.path" in src:
            violations.append(f"{py_file.name}: mutates/references sys.path")
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in forbidden:
                        violations.append(f"{py_file.name}: imports {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if getattr(node, "level", 0) > 0:
                    violations.append(f"{py_file.name}: relative import (level={node.level})")
                    continue
                mod = (node.module or "").split(".")[0]
                if mod in forbidden:
                    violations.append(f"{py_file.name}: from {node.module} import ...")
    return violations


def check_sync_purity() -> list[str]:
    """Assert syncs/*.py stays purely declarative with zero imperative imaging, geometry, or vendor imports."""
    violations = []
    forbidden = ("numpy", "cv2", "PIL", "scipy", "shapely", "vendor")
    for py_file in sorted((ROOT / "syncs").glob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in forbidden:
                        violations.append(f"syncs/{py_file.name}: imports {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").split(".")[0]
                if mod in forbidden:
                    violations.append(f"syncs/{py_file.name}: from {node.module} import ...")
    return violations


def check_vendor_hygiene() -> list[str]:
    """Assert zero sys.path mutations across runtime packages (contracts.py, vendor/py, server, engine, syncs, qa/gate.py)."""
    violations = []
    targets = []
    contracts_py = ROOT / "contracts.py"
    if contracts_py.is_file():
        targets.append(contracts_py)
    for pkg in ("vendor/py", "server", "engine", "syncs"):
        pdir = ROOT / pkg
        if pdir.exists():
            targets.extend(sorted(pdir.glob("*.py")))
    gate_py = ROOT / "qa" / "gate.py"
    if gate_py.is_file():
        targets.append(gate_py)
    for py_file in targets:
        txt = py_file.read_text(encoding="utf-8")
        if "sys.path" in txt:
            violations.append(f"{py_file.relative_to(ROOT)}: mutates/references sys.path")
    return violations


def _extract_vendor_target_names(node: ast.AST) -> list[str]:
    """Return referenced vendor.py leaf module names from an Import or ImportFrom AST node."""
    targets: list[str] = []
    if isinstance(node, ast.Import):
        for alias in node.names:
            parts = alias.name.split(".")
            if len(parts) >= 3 and parts[0] == "vendor" and parts[1] == "py":
                targets.append(parts[2])
    elif isinstance(node, ast.ImportFrom):
        mod = node.module or ""
        if node.level > 0:
            if mod:
                targets.append(mod.split(".")[0])
            else:
                targets.extend(alias.name.split(".")[0] for alias in node.names)
        else:
            parts = mod.split(".")
            if len(parts) >= 3 and parts[0] == "vendor" and parts[1] == "py":
                targets.append(parts[2])
            elif mod == "vendor.py":
                targets.extend(alias.name.split(".")[0] for alias in node.names)
    return targets


def check_vendor_ast_boundaries() -> list[str]:
    """Assert zero dead legacy modules and zero function-local vendor imports outside the legacy debt ledger."""
    violations = []
    vdir = ROOT / "vendor" / "py"
    if not vdir.exists():
        return violations
    for dead_name in sorted(_DEAD_VENDOR_MODULES):
        if (vdir / f"{dead_name}.py").exists():
            violations.append(f"vendor/py/{dead_name}.py: dead legacy module still present")
    for py_file in sorted(vdir.glob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for tgt in _extract_vendor_target_names(node):
                    if tgt in _DEAD_VENDOR_MODULES:
                        violations.append(f"vendor/py/{py_file.name}:{node.lineno}: imports dead module {tgt}")
        if py_file.name in _LOCAL_IMPORT_DEBT:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for sub in ast.walk(node):
                    if isinstance(sub, (ast.Import, ast.ImportFrom)):
                        for tgt in _extract_vendor_target_names(sub):
                            violations.append(
                                f"vendor/py/{py_file.name}:{sub.lineno} ({node.name}): "
                                f"function-local vendor import {tgt}"
                            )
    return violations


def check_incidental_tmp_coupling() -> list[str]:
    """Assert zero hardcoded temp (including bare /tmp) or scratch directory paths across runtime packages."""
    violations = []
    tmp_re = re.compile(r"(?:^|[^A-Za-z0-9_-])/" + "tmp" + r"(?:$|[^A-Za-z0-9_-])")
    scratch_needle = '"' + ".scra" + 'tch"'
    self_path = Path(__file__).resolve()
    candidates: list[tuple[str, Path]] = []
    contracts_py = ROOT / "contracts.py"
    if contracts_py.is_file():
        candidates.append(("contracts", contracts_py))
    for pkg in ("concepts", "syncs", "engine", "server", "qa", "web", "vendor/py"):
        pdir = ROOT / pkg
        if not pdir.exists():
            continue
        for fpath in sorted(pdir.rglob("*")):
            if fpath.resolve() == self_path:
                continue
            if fpath.is_file() and fpath.suffix in (".py", ".mjs", ".js", ".html", ".css"):
                candidates.append((pkg, fpath))
    for pkg, fpath in candidates:
        txt = fpath.read_text(encoding="utf-8", errors="ignore")
        if tmp_re.search(txt):
            violations.append(f"{fpath.relative_to(ROOT)} (/" + "tmp)")
        if scratch_needle in txt:
            violations.append(f"{fpath.relative_to(ROOT)} (.scratch)")
        if pkg in ("contracts", "concepts", "syncs", "server") and "gettempdir(" in txt:
            violations.append(f"{fpath.relative_to(ROOT)} (gettempdir)")
    return violations


def check_runtime_isolation() -> list[str]:
    """Verify in isolated subprocesses that ALL 8 Concepts avoid cross-domain transitive vendor monolith leaks."""
    checks = {
        "concepts.prompt_brief": (
            "bad = [m for m in sys.modules if m.startswith('vendor') or m == 'cv2']"
        ),
        "concepts.scene_adapter": (
            "bad = [m for m in sys.modules if m.startswith('vendor.py.stack_painter') "
            "or m in ('vendor.py.assembly_guide_v2', 'vendor.py.custom_frames_v2', "
            "'vendor.py.r19_certifier_v8', 'vendor.py.r16_certifier_v6', 'vendor.py.depth_helper', "
            "'vendor.py.preview_renderer', 'vendor.py.vision_cli')]"
        ),
        "concepts.mat_frame": (
            "bad = [m for m in sys.modules if m.startswith('vendor.py.stack_painter') "
            "or m in ('vendor.py.assembly_guide_v2', 'vendor.py.r19_certifier_v8', 'vendor.py.depth_helper')]"
        ),
        "concepts.peel_integrity": (
            "bad = [m for m in sys.modules if m.startswith('vendor.py.stack_painter') "
            "or m in ('vendor.py.assembly_guide_v2', 'vendor.py.depth_helper')]"
        ),
        "concepts.cricut_exporter": (
            "bad = [m for m in sys.modules if m.startswith('vendor.py.stack_painter') "
            "or m in ('vendor.py.assembly_guide_v2', 'vendor.py.depth_helper', "
            "'vendor.py.custom_frames_v2', 'vendor.py.r19_certifier_v8', 'vendor.py.r16_certifier_v6', 'vendor.py.vision_cli')]"
        ),
        "concepts.quality_gate": (
            "bad = [m for m in sys.modules if m.startswith('vendor.py.stack_painter') "
            "or m in ('vendor.py.assembly_guide_v2', 'vendor.py.depth_helper', 'vendor.py.vision_cli')]"
        ),
        "concepts.assembly_guide": (
            "bad = [m for m in sys.modules if m.startswith('vendor.py.stack_painter') "
            "or m in ('vendor.py.depth_helper', 'vendor.py.custom_frames_v2', "
            "'vendor.py.r19_certifier_v8', 'vendor.py.led_lightbox_v2', 'vendor.py.exact_frame_fit', 'vendor.py.vision_cli')]"
        ),
        "concepts.layer_stack": (
            "bad = [m for m in sys.modules if m in ('vendor.py.assembly_guide_v2', 'vendor.py.custom_frames_v2', "
            "'vendor.py.r19_certifier_v8', 'vendor.py.r16_certifier_v6', 'vendor.py.preview_renderer')]"
        ),
        "server.app": (
            "bad = [m for m in sys.modules if m in ('qa.gate', 'vendor.py.r19_certifier_v8', 'vendor.py.r16_certifier_v6')]"
        ),
    }
    errs = []
    for mod, expr in checks.items():
        code = f"import sys, {mod}; {expr}; assert not bad, f'{mod} leaked cross-domain modules: {{bad}}'"
        proc = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True)
        if proc.returncode != 0:
            errs.append(proc.stderr.strip() or f"{mod} runtime isolation check failed")
    return errs


def main() -> None:
    errs = (
        check_contracts_purity()
        + check_concept_purity()
        + check_sync_purity()
        + check_vendor_hygiene()
        + check_vendor_ast_boundaries()
        + check_incidental_tmp_coupling()
        + check_runtime_isolation()
    )
    if errs:
        for e in errs:
            print("VIOLATION:", e)
        sys.exit(1)
    print(
        "ARCHITECTURE LINT PASS: 8/8 Concepts runtime- & AST-isolated (pure stdlib contracts.py, 0 cross-imports, "
        "0 cross-domain vendor monoliths or active local leaks, 0 dead legacy modules, "
        "0 imperative imaging/vendor imports in syncs/, 0 runtime sys.path mutations, 0 incidental temp/scratch paths)."
    )


if __name__ == "__main__":
    main()
