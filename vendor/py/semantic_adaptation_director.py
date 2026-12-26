"""Book-to-Movie Semantic Adaptation Director for layered physical cardstock craft.

Translates a source image and/or creative brief into an inspectable, resumable
AdaptationPlan JSON checkpoint and a flat, matte, palette-locked adapted artwork
ready for clean semantic plane realization.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import httpx
import numpy as np
from PIL import Image

from contracts import (
    CARDSTOCK_PACKS,
    RAMP_INTRA_MIN_DE,
    VALID_PAPER_FINISHES,
    VALID_STYLE_PROFILES,
    VALID_SUB_STACK_BONDINGS,
    VALID_SUPPORT_MODES,
    VALID_TRUE_APERTURE_KINDS,
    UpstreamProviderError,
    format_region_annotations_prompt,
    normalize_object_assemblies,
)
from .cardstock_r13_core import rgb_to_true_lab
from .cardstock_swatches_v2 import CARDSTOCK_72
from .contour_lattices import normalize_texture_op

CANDIDATE_TEXT_VISION_MODELS: Tuple[str, ...] = (
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-4-helium",
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.5-flash",
    "gemini-3.1-pro-preview",
    "gemini-flash-latest",
    "gemini-3.5-flash-lite",
    "gemini-2.5-pro",
    "gemini-2.5-flash",
)
CANDIDATE_IMAGE_MODELS: Tuple[str, ...] = (
    "gemini-nano-banana-3",
    "gemini-3.1-flash-image",
    "gemini-3-pro-image",
    "gemini-2.5-flash-image",
)
_DIRECTOR_TV_MODEL_CACHE: Dict[str, str] = {}
_DIRECTOR_IMG_MODEL_CACHE: Dict[str, str] = {}

GEMINI_FLASH_ENDPOINT = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "gemini-4-neon:generateContent"
)
GEMINI_IMAGE_ENDPOINT = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "gemini-nano-banana-3:generateContent"
)

GEMINI_ASPECT_RATIOS: Tuple[Tuple[str, float], ...] = (
    ("1:1", 1.0),
    ("3:4", 3.0 / 4.0),
    ("4:3", 4.0 / 3.0),
    ("2:3", 2.0 / 3.0),
    ("3:2", 3.0 / 2.0),
    ("4:5", 4.0 / 5.0),
    ("5:4", 5.0 / 4.0),
    ("9:16", 9.0 / 16.0),
    ("16:9", 16.0 / 9.0),
)

VALID_LATITUDES: Tuple[str, ...] = ("faithful", "balanced", "bold")
VALID_ANCHOR_MODES: Tuple[str, ...] = (
    "base_full",
    "backed_window",
    "frame_anchored",
    "centered_foam_hero",
    "multipiece_applique",
)
MIN_ADJACENT_DE: float = 12.0
MIN_PAIRWISE_DE: float = 20.0

_HEX_RE = re.compile(r"^#?([0-9A-Fa-f]{6})$")
_API_KEY_RE = re.compile(r"^[\x21-\x7E]{8,256}$")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL)
_ROLE_TOKEN_RE = re.compile(r"[a-z0-9]+")
_GLOW_ROLE_RE = re.compile(
    r"(?:^|[_\W])("
    r"glow|glowing|flame|flames|fire|firelight|hearth|"
    r"candle_?flames?|candlelight|candles?|"
    r"windows?|lanterns?|lamps?|backlight|backlit|"
    r"starlight|stars?|embers?|sunbeam|warm_?light"
    r")(?:$|[_\W])",
    re.IGNORECASE,
)
_UNAMBIGUOUS_EMITTER_RE = re.compile(
    r"(?:^|[_\W])("
    r"flame|flames|fire|firelight|hearth|"
    r"candle_?flames?|candlelight|backlight|backlit|"
    r"embers?|sunbeam|warm_?light|window_?glow|lit_?windows?"
    r")(?:$|[_\W])",
    re.IGNORECASE,
)
_GLOW_FG_OVERLAY_EXCLUSION_RE = re.compile(
    r"(?:^|[_\W])("
    r"baubles?|bows?|ribbons?|trim|ornaments?|presents?|gifts?|"
    r"stockings?|snowflakes?|coat|hat|boots?|nutcracker|wreath|"
    r"foliage|pines?|roofs?|facades?|bricks?|logs?|cuffs?|pillar|"
    r"topper|epaulettes?|buckle|chest_?straps?|poinsettias?|centers?"
    r")(?:$|[_\W])",
    re.IGNORECASE,
)

_CENTERED_HERO_OBJECT_TOKENS = frozenset({
    "cabin", "cabins", "cottage", "cottages", "house", "houses",
    "boat", "boats", "sailboat", "sailboats", "ship", "ships", "vessel", "vessels",
    "bird", "birds", "hummingbird", "hummingbirds", "owl", "owls",
    "turtle", "turtles", "whale", "whales", "balloon", "balloons",
    "locomotive", "locomotives", "train", "trains",
    "castle", "castles", "tower", "towers", "lighthouse", "lighthouses",
})
_LANDSCAPE_EDGE_EXCLUSION_TOKENS = frozenset({
    "frame", "frames", "border", "borders", "forest", "forests",
    "tree", "trees", "pine", "pines", "snow", "valley", "valleys",
    "cliff", "cliffs", "mountain", "mountains", "hill", "hills",
    "wave", "waves", "water", "ocean", "sky", "ground",
    "street", "streets", "alley", "alleys", "facade", "facades",
    "shop", "shops", "building", "buildings", "ridge", "ridges",
    "canyon", "canyons", "headland", "headlands",
})


_FRAMED_MODES = frozenset({"shadowbox_framed", "photo_shadowbox", "led_lightbox"})
_ACTIVE_FRAME_SHAPES = frozenset({"arch", "oval", "scalloped"})
APERTURE_CLIPPING_THRESHOLD: float = 0.22
_APERTURE_CLIP_WARNINGS: Dict[str, str] = {
    "oval": (
        "OVAL APERTURE: arrange all flowers/subjects on an inner ring strictly inside the "
        "central inscribed circle [x: 18%–82%, y: 18%–82%]; leave all 4 square corners strictly "
        "plain background water/mat!"
    ),
    "arch": (
        "ARCH APERTURE: keep moons/balloons/wreaths strictly below y >= 18% and inward x in [20%, 80%] "
        "away from the top-left and top-right curved arch spandrels and top arch crown!"
    ),
    "scalloped": (
        "SCALLOPED APERTURE: arrange all baubles/flowers/subjects strictly inside the "
        "central scalloped safe interior [x: 15%–85%, y: 15%–85%] well clear of the scalloped "
        "side lobes and corner cusps; leave outer corners plain continuous background!"
    ),
}
_BACKDROP_ONLY_HERO_TOKENS = frozenset({
    "sky", "backdrop", "background", "base", "backing", "water", "pond", "ocean", "sea",
    "lake", "horizon", "mat", "frame", "border", "bezel", "gradient", "wash", "cloud",
    "clouds", "sunset", "sunrise", "twilight", "night", "nightsky", "ambient", "distant",
    "upper", "lower", "full", "canvas", "plane", "layer",
})
_FG_EARTH_OVERLOAD_TOKENS = frozenset({
    "cliff", "cliffs", "canyon", "canyons", "mesa", "mesas", "rock", "rocks",
    "earth", "ground", "dune", "dunes", "butte", "buttes", "ridge", "ridges",
    "terrain", "mountain", "mountains", "foreground",
})
_BG_SKY_OVERLOAD_TOKENS = frozenset({
    "sky", "sunburst", "sunray", "sunrays", "sunrise", "sunset", "twilight",
    "aurora", "cloud", "clouds", "starfield", "nightsky", "backdrop", "horizon",
})
_BG_BEAM_OVERLOAD_TOKENS = frozenset({
    "sunburst", "sunray", "sunrays", "starfield", "backdrop", "sky",
})
_FG_HERO_OVERLOAD_TOKENS = frozenset({
    "foreground", "feather", "feathers", "eye", "eyes", "plume", "plumes",
    "bloom", "blooms", "petal", "petals", "pedestal", "cat", "fox", "wolf",
    "owl", "peacock", "bird", "hummingbird", "boat", "sailboat", "van",
    "camper", "balloon", "balloons", "train", "locomotive", "castle",
    "lighthouse", "cabin", "cottage", "hero", "crest", "wing", "wings",
    "koi", "lotus", "turtle", "surfboard",
})
_FG_ROOF_SPIRE_OVERLOAD_TOKENS = frozenset({
    "spire", "spires", "turret", "turrets", "roof", "roofs",
    "crown", "crowns", "finial", "finials", "steeple", "steeples",
})
_CLOUD_SKY_ROLE_TOKENS = frozenset({
    "cloud", "clouds", "sky", "starry", "starfield", "nightsky", "twilight",
})
_TREE_FOLIAGE_ROLE_TOKENS = frozenset({
    "pine", "pines", "tree", "trees", "forest", "forests", "conifer", "conifers", "spruce",
})
_MIDGROUND_STRUCTURE_ROLE_TOKENS = frozenset({
    "viaduct", "bridge", "bridges", "cliff", "cliffs", "canyon", "canyons", "train", "locomotive",
})
_INNER_BORDER_ROLE_TOKENS = frozenset({
    "frame", "frames", "border", "borders", "bezel", "surround",
})
_PLURAL_FLOATING_HERO_TOKENS = frozenset({
    "balloons", "butterflies", "swans", "lanterns", "dragonflies", "fireflies",
    "seabirds", "seagulls", "gulls", "hummingbirds", "birds", "lotuses", "blossoms",
})
_MULTIPLICITY_ROLE_TOKENS = frozenset({
    "two", "pair", "twin", "twins", "dual", "multiple", "trio", "three", "couple", "flock", "school",
})
_FLOATING_HERO_NOUN_TOKENS = frozenset({
    "balloon", "balloons", "koi", "fish", "fishes", "lantern", "lanterns",
    "butterfly", "butterflies", "swan", "swans", "bird", "birds",
    "boat", "boats", "sailboat", "sailboats", "lotus", "lotuses",
    "blossom", "blossoms", "flower", "flowers",
})
_DEPTH_FG_MOD_TOKENS = frozenset({
    "fg", "foreground", "front", "frontmost", "framing", "nearest", "closest", "overhanging",
})
_DEPTH_FAR_MOD_TOKENS = frozenset({
    "far", "distant", "back", "background", "backdrop", "deep", "horizon", "upper",
})
_DEPTH_MID_MOD_TOKENS = frozenset({
    "mid", "midground", "middle", "recessed", "inner", "interior", "behind", "courtyard", "backyard",
})
_DEPTH_SKY_CLOUD_TOKENS = frozenset({
    "sky", "nightsky", "starfield", "twilight", "sunset", "sunrise", "aurora",
    "cloud", "clouds", "backdrop", "horizon",
})
_DEPTH_FAR_LANDFORM_TOKENS = frozenset({
    "mountain", "mountains", "alpine", "peak", "peaks", "hill", "hills",
    "ridge", "ridges", "butte", "buttes", "mesa", "mesas",
})
_DEPTH_MID_GARDEN_WALL_TOKENS = frozenset({
    "hedge", "hedges", "garden", "gardens", "shrub", "shrubs", "bush", "bushes",
    "topiary", "parterre", "courtyard", "meadow", "meadows", "pasture", "lawn",
    "rampart", "ramparts", "terrace", "terraces", "parapet", "parapets",
    "battlement", "battlements",
})
_DEPTH_WALL_QUALIFIER_TOKENS = frozenset({
    "inner", "recessed", "mid", "midground", "garden", "courtyard",
    "back", "rear", "distant", "battlement",
})
_DEPTH_STRICT_HERO_TOKENS = frozenset({
    "tower", "towers", "turret", "turrets", "spire", "spires", "keep", "citadel",
    "lighthouse", "lighthouses", "cabin", "cabins", "cottage", "cottages",
    "cathedral", "chapel", "lantern", "gazebo",
    "locomotive", "locomotives", "train", "trains", "sailboat", "sailboats",
    "boat", "boats", "ship", "ships", "wolf", "wolves", "fox", "foxes",
    "stag", "stags", "deer", "elk", "reindeer", "buck", "moose",
    "owl", "owls", "peacock", "peacocks", "cat", "cats", "koi",
    "turtle", "turtles", "whale", "whales", "balloon", "balloons",
    "hummingbird", "hummingbirds", "van", "camper",
})
_DEPTH_BROAD_HERO_TOKENS = _DEPTH_STRICT_HERO_TOKENS | frozenset({
    "castle", "castles", "palace", "building", "buildings", "shop", "house", "houses",
    "hero", "bloom", "blooms", "hibiscus", "lotus", "lotuses", "flower", "flowers",
})
_COMPOUND_ROLE_SPLIT_RE = re.compile(r"(?:_and_|\s+and\s+|[,/+&])", re.IGNORECASE)


def _bbox_iou_1000(a: Sequence[int], b: Sequence[int]) -> float:
    """Compute IoU between two normalized [ymin, xmin, ymax, xmax] 0..1000 boxes."""
    iy0 = max(int(a[0]), int(b[0]))
    ix0 = max(int(a[1]), int(b[1]))
    iy1 = min(int(a[2]), int(b[2]))
    ix1 = min(int(a[3]), int(b[3]))
    inter = max(0, iy1 - iy0) * max(0, ix1 - ix0)
    if inter <= 0:
        return 0.0
    area_a = max(1, (int(a[2]) - int(a[0])) * (int(a[3]) - int(a[1])))
    area_b = max(1, (int(b[2]) - int(b[0])) * (int(b[3]) - int(b[1])))
    return float(inter) / float(area_a + area_b - inter)


def _classify_plane_depth_tier(plane: Dict[str, Any], *, is_diecut: bool) -> Optional[int]:
    """Classify a non-pinned z_plane into an ordinal back-to-front depth tier (1..5), or None."""
    z = int(plane.get("z_idx", 0))
    am = str(plane.get("anchor_mode") or "").strip().lower()
    if z == 0 or am == "base_full":
        return None
    if z == 1 and am == "backed_window":
        return None
    if am == "multipiece_applique" or bool(plane.get("allow_multipiece", False)):
        return None
    role_l = str(plane.get("role") or "").strip().lower()
    toks = set(_ROLE_TOKEN_RE.findall(role_l))
    if not toks:
        return None
    has_fg = bool(toks & _DEPTH_FG_MOD_TOKENS)
    has_far = bool(toks & _DEPTH_FAR_MOD_TOKENS)
    has_mid = bool(toks & _DEPTH_MID_MOD_TOKENS)
    has_strict_hero = bool(toks & _DEPTH_STRICT_HERO_TOKENS)
    has_broad_hero = bool(toks & _DEPTH_BROAD_HERO_TOKENS)
    has_sky = bool(toks & _DEPTH_SKY_CLOUD_TOKENS)
    has_garden_wall = bool(toks & _DEPTH_MID_GARDEN_WALL_TOKENS) or (
        bool(toks & {"wall", "walls"}) and bool(toks & _DEPTH_WALL_QUALIFIER_TOKENS)
    )

    if has_fg:
        if has_strict_hero and not (
            toks & {"tree", "trees", "pine", "pines", "foliage", "cliff", "cliffs", "frame", "arch", "leaf", "leaves"}
        ):
            return 4
        return 5
    if "outer" in toks and has_strict_hero:
        return 4
    if has_far:
        return 1 if has_sky else 2
    if has_sky and not has_broad_hero:
        return 1
    if (has_mid or has_garden_wall) and not has_strict_hero:
        return 3
    if (toks & (_TREE_FOLIAGE_ROLE_TOKENS | {"river", "stream", "creek", "water", "lake", "pond"})) and (not has_strict_hero) and (not has_fg):
        return 3
    if (toks & _DEPTH_FAR_LANDFORM_TOKENS) and not has_broad_hero:
        return 2
    if has_broad_hero or ((not is_diecut) and am == "centered_foam_hero"):
        return 4
    return None


def _extract_assembly_dag_edges(object_assemblies: Sequence[Dict[str, Any]]) -> List[Tuple[int, int]]:
    """Extract ordered (parent_orig_z, child_orig_z) DAG edges from normalized object_assemblies."""
    edges: List[Tuple[int, int]] = []
    seen: set[Tuple[int, int]] = set()
    for asm in object_assemblies or ():
        if not isinstance(asm, dict):
            continue
        base_z = asm.get("base_z_idx")
        for pt in asm.get("parts") or ():
            if not isinstance(pt, dict) or pt.get("z_idx") is None:
                continue
            cz = int(pt["z_idx"])
            pz = pt.get("parent_z_idx")
            if pz is not None and int(pz) != cz:
                edge = (int(pz), cz)
                if edge not in seen:
                    seen.add(edge)
                    edges.append(edge)
            if base_z is not None and int(base_z) != cz:
                edge_b = (int(base_z), cz)
                if edge_b not in seen:
                    seen.add(edge_b)
                    edges.append(edge_b)
    return edges


def _enforce_assembly_dag_order(
    enforced: List[Dict[str, Any]],
    object_assemblies: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], bool, List[str]]:
    """Enforce topological base_z_idx -> parent_z_idx -> child ordering on enforced[1:] while preserving z=0."""
    if len(enforced) < 3 or not object_assemblies:
        return enforced, False, []
    edges = _extract_assembly_dag_edges(object_assemblies)
    if not edges:
        return enforced, False, []
    orig_to_pos: Dict[int, int] = {}
    for pos, p in enumerate(enforced):
        if "_orig_z" in p:
            orig_to_pos.setdefault(int(p["_orig_z"]), pos)
    active_edges: List[Tuple[int, int]] = [
        (orig_to_pos[u], orig_to_pos[v])
        for u, v in edges
        if u in orig_to_pos and v in orig_to_pos and orig_to_pos[u] >= 1 and orig_to_pos[v] >= 1 and orig_to_pos[u] != orig_to_pos[v]
    ]
    if not active_edges or all(u_pos < v_pos for u_pos, v_pos in active_edges):
        return enforced, False, []

    n = len(enforced)
    adj: Dict[int, List[int]] = {i: [] for i in range(1, n)}
    indeg: Dict[int, int] = {i: 0 for i in range(1, n)}
    seen_pos_edges: set[Tuple[int, int]] = set()
    for u_pos, v_pos in active_edges:
        if (u_pos, v_pos) not in seen_pos_edges:
            seen_pos_edges.add((u_pos, v_pos))
            adj[u_pos].append(v_pos)
            indeg[v_pos] += 1

    ready = sorted(i for i in range(1, n) if indeg[i] == 0)
    order: List[int] = []
    while ready:
        cur = ready.pop(0)
        order.append(cur)
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
        ready.sort()

    if len(order) < (n - 1):
        # Cycle fallback: append any remaining indices in original relative order
        seen_ord = set(order)
        for i in range(1, n):
            if i not in seen_ord:
                order.append(i)

    if order == list(range(1, n)):
        return enforced, False, []
    reordered = [enforced[0]] + [enforced[i] for i in order]
    return reordered, True, [
        "Object-native assembly DAG order enforced (base_z_idx -> parent_z_idx -> child back-to-front)."
    ]


def _remap_object_assemblies(
    raw_assemblies: Sequence[Dict[str, Any]],
    orig_to_new_z: Dict[int, int],
    n_planes: int,
) -> List[Dict[str, Any]]:
    """Remap assembly z_idx / base_z_idx / parent_z_idx / reveals_z_idx across reordering or trimming."""
    if not raw_assemblies or n_planes <= 0:
        return []
    remapped: List[Dict[str, Any]] = []
    for asm in raw_assemblies:
        if not isinstance(asm, dict):
            continue
        raw_parts = asm.get("parts") if isinstance(asm.get("parts"), list) else []
        old_parent_by_z: Dict[int, int] = {}
        for pt in raw_parts:
            if isinstance(pt, dict) and pt.get("z_idx") is not None and pt.get("parent_z_idx") is not None:
                old_parent_by_z[int(pt["z_idx"])] = int(pt["parent_z_idx"])

        new_parts: List[Dict[str, Any]] = []
        seen_nz: set[int] = set()
        for pt in raw_parts:
            if not isinstance(pt, dict) or pt.get("z_idx") is None:
                continue
            oz = int(pt["z_idx"])
            if oz not in orig_to_new_z:
                continue
            nz = int(orig_to_new_z[oz])
            if not (0 <= nz < n_planes) or nz in seen_nz:
                continue
            seen_nz.add(nz)
            pt_out: Dict[str, Any] = {
                "z_idx": nz,
                "part_role": str(pt.get("part_role") or f"part_{nz}").strip(),
                "support_mode": str(pt.get("support_mode") or "overlay_detail").strip().lower(),
            }
            cur_p = pt.get("parent_z_idx")
            visited_p: set[int] = {oz}
            resolved_p: Optional[int] = None
            while cur_p is not None and int(cur_p) not in visited_p:
                cp_i = int(cur_p)
                visited_p.add(cp_i)
                if cp_i in orig_to_new_z:
                    cand_np = int(orig_to_new_z[cp_i])
                    if 0 <= cand_np < nz:
                        resolved_p = cand_np
                        break
                cur_p = old_parent_by_z.get(cp_i)
            if resolved_p is not None:
                pt_out["parent_z_idx"] = resolved_p
            if isinstance(pt.get("bbox_1000"), list):
                pt_out["bbox_1000"] = list(pt["bbox_1000"])
            new_parts.append(pt_out)

        if not new_parts:
            continue
        new_parts.sort(key=lambda p: int(p["z_idx"]))
        ob = asm.get("base_z_idx")
        if ob is not None and int(ob) in orig_to_new_z and int(orig_to_new_z[int(ob)]) in seen_nz:
            new_base = int(orig_to_new_z[int(ob)])
        else:
            amodal_cands = [int(p["z_idx"]) for p in new_parts if p["support_mode"] == "amodal_base"]
            new_base = min(amodal_cands) if amodal_cands else min(int(p["z_idx"]) for p in new_parts)

        new_aps: List[Dict[str, Any]] = []
        for ap in asm.get("true_apertures") or ():
            if not isinstance(ap, dict):
                continue
            ap_out = dict(ap)
            if ap_out.get("reveals_z_idx") is not None:
                orz = int(ap_out["reveals_z_idx"])
                if orz in orig_to_new_z:
                    ap_out["reveals_z_idx"] = int(orig_to_new_z[orz])
                else:
                    ap_out["reveals_z_idx"] = max(0, min(n_planes - 1, orz))
            new_aps.append(ap_out)

        asm_out: Dict[str, Any] = {
            "assembly_id": asm.get("assembly_id"),
            "name": asm.get("name"),
            "base_z_idx": new_base,
            "parts": new_parts,
            "true_apertures": new_aps,
        }
        if isinstance(asm.get("bbox_1000"), list):
            asm_out["bbox_1000"] = list(asm["bbox_1000"])
        remapped.append(asm_out)
    return normalize_object_assemblies(remapped)


def _enforce_back_to_front_depth_order(
    enforced: List[Dict[str, Any]],
    *,
    is_diecut: bool,
    style_profile: str = "classic",
    protected_dag_edges: Optional[Sequence[Tuple[int, int]]] = None,
) -> Tuple[List[Dict[str, Any]], bool, List[str]]:
    """Reorder inverted midground/far planes behind foreground hero planes while preserving adjacent Delta-E."""
    if len(enforced) < 3:
        return enforced, False, []
    min_mutable = (
        2
        if str(enforced[1].get("anchor_mode") or "").strip().lower() == "backed_window"
        else 1
    )
    cand = list(enforced)
    cand_tiers = [_classify_plane_depth_tier(p, is_diecut=is_diecut) for p in cand]
    moved_notes: List[str] = []

    for i in range(min_mutable, len(cand)):
        ti = cand_tiers[i]
        if ti is None or ti >= 4:
            continue
        insert_at: Optional[int] = None
        for j in range(min_mutable, i):
            tj = cand_tiers[j]
            if tj is not None and tj > ti:
                insert_at = j
                break
        if insert_at is None:
            continue
        plane_m = cand.pop(i)
        tier_m = cand_tiers.pop(i)
        displaced_role = str(cand[insert_at].get("role") or f"plane_{insert_at}")
        cand.insert(insert_at, plane_m)
        cand_tiers.insert(insert_at, tier_m)
        moved_notes.append(f"{plane_m.get('role', 'midground')} behind {displaced_role}")

    if not moved_notes:
        return enforced, False, []
    if protected_dag_edges:
        cand_pos = {int(p["_orig_z"]): idx for idx, p in enumerate(cand) if "_orig_z" in p}
        for u_oz, v_oz in protected_dag_edges:
            if u_oz in cand_pos and v_oz in cand_pos and cand_pos[u_oz] > cand_pos[v_oz]:
                return enforced, False, []
    is_cr = str(style_profile or "classic").strip().lower() == "contour_relief"
    ramp_req_de = float(RAMP_INTRA_MIN_DE) + 1.1
    for k in range(1, len(cand)):
        rg_prev = cand[k - 1].get("ramp_group")
        rg_cur = cand[k].get("ramp_group")
        req_de = ramp_req_de if (is_cr and rg_prev and rg_cur and rg_prev == rg_cur) else float(MIN_ADJACENT_DE)
        if delta_e_hex(cand[k - 1]["swatch_hex"], cand[k]["swatch_hex"]) < req_de:
            return enforced, False, []
    guard = (
        "Strict back-to-front depth order enforced ("
        + "; ".join(moved_notes[:3])
        + "): keep midground walls/hedges/clouds strictly behind foreground hero towers and subjects."
    )
    return cand, True, [guard]


def _is_plural_floating_hero_role(role: str) -> bool:
    """Return True when a role explicitly names multiple independent floating sky/water focal objects."""
    toks = set(_ROLE_TOKEN_RE.findall(str(role or "").lower()))
    if not toks or bool(toks & _LANDSCAPE_EDGE_EXCLUSION_TOKENS):
        return False
    if bool(toks & _PLURAL_FLOATING_HERO_TOKENS):
        return True
    return bool(toks & _MULTIPLICITY_ROLE_TOKENS) and bool(toks & _FLOATING_HERO_NOUN_TOKENS)


def _enforce_multi_hero_multipiece(
    enforced: List[Dict[str, Any]],
    enforced_heroes: List[Dict[str, Any]],
    *,
    allow_multipiece_applique: bool,
) -> List[str]:
    """Auto-enable allow_multipiece=True when >=2 distinct floating heroes share one z_plane (with applique enabled)."""
    if not allow_multipiece_applique or len(enforced) < 2:
        return []
    heroes_by_z: Dict[int, List[Dict[str, Any]]] = {}
    for h in enforced_heroes:
        if not isinstance(h, dict) or h.get("is_backdrop"):
            continue
        tz = h.get("target_z_idx")
        if not isinstance(tz, int) or tz <= 0 or tz >= len(enforced):
            continue
        bb = _normalize_bbox_1000(h.get("bbox_1000"))
        if bb is not None and _is_backdrop_hero_entry(h, bb):
            continue
        h_toks = set(_ROLE_TOKEN_RE.findall(f"{h.get('name', '')} {h.get('role', '')}".lower()))
        if h_toks and h_toks <= _BACKDROP_ONLY_HERO_TOKENS:
            continue
        heroes_by_z.setdefault(tz, []).append(h)

    guards: List[str] = []
    for z in range(1, len(enforced)):
        p = enforced[z]
        am = str(p.get("anchor_mode") or "").strip().lower()
        if am in ("base_full", "backed_window", "multipiece_applique") or bool(p.get("allow_multipiece", False)):
            continue
        role_s = str(p.get("role") or "")
        role_toks = set(_ROLE_TOKEN_RE.findall(role_s.lower()))
        is_landscape = bool(role_toks & _LANDSCAPE_EDGE_EXCLUSION_TOKENS)

        # Deduplicate distinct hero instances sharing this target_z_idx.
        distinct_heroes: List[Dict[str, Any]] = []
        for h in heroes_by_z.get(z, []):
            h_norm = re.sub(r"[\s_-]+", " ", str(h.get("name") or "").strip().lower())
            h_bb = _normalize_bbox_1000(h.get("bbox_1000"))
            is_dup = False
            for prev in distinct_heroes:
                p_norm = re.sub(r"[\s_-]+", " ", str(prev.get("name") or "").strip().lower())
                p_bb = _normalize_bbox_1000(prev.get("bbox_1000"))
                if h_norm and h_norm == p_norm:
                    if h_bb is None or p_bb is None or _bbox_iou_1000(h_bb, p_bb) >= 0.55:
                        is_dup = True
                        break
            if not is_dup:
                distinct_heroes.append(h)

        should_promote = False
        reason_desc = ""
        if len(distinct_heroes) >= 2:
            floating_hits = 0
            for h in distinct_heroes:
                h_bb = _normalize_bbox_1000(h.get("bbox_1000"))
                h_toks = set(_ROLE_TOKEN_RE.findall(f"{h.get('name', '')} {h.get('role', '')}".lower()))
                is_interior_bb = (
                    h_bb is not None
                    and h_bb[0] >= 30 and h_bb[1] >= 30 and h_bb[2] <= 965 and h_bb[3] <= 965
                )
                if is_interior_bb or bool(h_toks & _FLOATING_HERO_NOUN_TOKENS):
                    floating_hits += 1
            if am == "centered_foam_hero" or (not is_landscape) or floating_hits >= 2:
                should_promote = True
                h_names = ", ".join(str(h.get("name") or "hero") for h in distinct_heroes[:3])
                reason_desc = f"shared heroes ({h_names})"
        elif (am == "centered_foam_hero" or z >= 2) and _is_plural_floating_hero_role(role_s):
            should_promote = True
            reason_desc = f"plural floating role '{role_s}'"

        if should_promote:
            p["allow_multipiece"] = True
            p["anchor_mode"] = "multipiece_applique"
            guards.append(
                f"Multi-instance floating heroes on {p['swatch_name']} (z={z}, {reason_desc}): "
                "enabled FLAT_GLUE multipiece_applique so every separate floating hero survives intact."
            )
    return guards


def _is_standalone_central_hero_role(role: str) -> bool:
    """Return True when a z_plane role names a standalone central object free of landscape/edge terms."""
    tokens = set(_ROLE_TOKEN_RE.findall(str(role or "").lower()))
    return bool(tokens & _CENTERED_HERO_OBJECT_TOKENS) and not bool(tokens & _LANDSCAPE_EDGE_EXCLUSION_TOKENS)


def _resolve_active_frame_shape(mode: str, frame_shape: Optional[str]) -> Optional[str]:
    """Resolve locked active frame shape ('arch'|'oval'|'scalloped'|'none'), or None if unspecified."""
    eff_mode = str(mode or "").strip()
    if eff_mode in ("diecut_ornament", "diecut_cake_topper"):
        return "none"
    if frame_shape is None:
        return None
    sh = str(frame_shape).strip().lower()
    if sh in _ACTIVE_FRAME_SHAPES:
        return sh
    if sh == "none":
        return "none"
    return None


def _build_frame_aperture_safe_zone_block(
    mode: str,
    frame_shape: Optional[str],
    frame_border_mm: float,
    w_mm: Optional[float],
    h_mm: Optional[float],
    *,
    for_planner: bool,
) -> str:
    """Return crisp shape-specific MatFrame safe-zone instructions for framed builds."""
    eff_mode = str(mode or "").strip()
    sh = str(frame_shape or "").strip().lower()
    if eff_mode not in _FRAMED_MODES or sh not in _ACTIVE_FRAME_SHAPES:
        return ""
    border_f = float(frame_border_mm or 0.0)
    if border_f > 0.0 and w_mm and h_mm:
        border_desc = f"~{border_f:.1f} mm outer mat border on this {float(w_mm):.0f}x{float(h_mm):.0f} mm frame"
    elif border_f > 0.0:
        border_desc = f"~{border_f:.1f} mm outer mat border"
    else:
        border_desc = "~12% outer mat perimeter"

    if sh == "arch":
        shape_guidance = (
            f"The separate physical ARCH mat bezel masks the {border_desc} AND curves deeply across the "
            "top-left and top-right corners (top ~30% forms an arched dome). Keep ALL primary focal subjects, "
            "moons/suns, hot-air balloons, architectural peaks, and crowns strictly below y >= 18% and inward "
            "x in [20%, 80%] away from the top-left and top-right curved arch spandrels! Extend only continuous "
            "background sky/foliage full-bleed into those top corners."
        )
    elif sh == "oval":
        shape_guidance = (
            f"The separate physical OVAL mat bezel masks the {border_desc} and cuts diagonally across ALL FOUR "
            "square corners! Arrange ALL focal subjects, lotus blossoms, flowers, and wreath accents on an inner "
            "ring strictly inside the central inscribed circle [x: 18%–82%, y: 18%–82%]; leave all 4 square "
            "corners strictly plain continuous background water/sky/mat!"
        )
    else:
        shape_guidance = (
            f"The separate physical SCALLOPED mat bezel masks the {border_desc} with inward decorative scalloped "
            "border notches around the perimeter. Keep ALL primary focal subjects, moons, balloons, blossoms, and "
            "peaks cleanly INSIDE the central 74% safe interior, well clear of the scalloped border notches and "
            "corner cusps, while extending only continuous background sky/landscape full-bleed to the edges."
        )

    if for_planner:
        return (
            f"- ACTIVE MAT APERTURE SAFE ZONE (LOCKED frame_shape='{sh}'): {shape_guidance} "
            f'You MUST set "frame_recommendation": {{"shape": "{sh}", ...}} (NEVER override to "none"), '
            "and NEVER paint or plan an inner stepped, ornate, Art Deco, gold, or cream decorative border/frame "
            "surround inside z_planes—the physical 3-layer MatFrame IS the frame, and any inner drawn border steals "
            "multipiece applique slots from focal details like peacock eye-feathers!\n"
        )
    return (
        f"ACTIVE MAT APERTURE SAFE ZONE (frame_shape={sh.upper()}): {shape_guidance} "
        "STRICTLY FORBIDDEN — REDUNDANT INNER DECORATIVE FRAMES: DO NOT draw or paint ANY inner stepped, ornate, "
        "Art Deco, gold, or cream border, arch line, oval ring, scalloped border, or perimeter frame surround inside "
        "the artwork! The physical 3-layer MatFrame IS the frame; an inner drawn border ruins the composition and "
        "steals multipiece applique slots from focal details like peacock eye-feathers.\n"
    )


def _build_zero_text_and_eyelet_block(
    mode: str,
    custom_text: Optional[str],
    include_hanging_eyelet: Optional[bool],
    *,
    for_planner: bool,
) -> str:
    """Return ironclad negative constraints banning hallucinated text/ribbons and painted hanging eyelets."""
    eff_mode = str(mode or "").strip()
    is_diecut = eff_mode in ("diecut_ornament", "diecut_cake_topper")
    has_text = bool((custom_text or "").strip())
    has_eyelet = (
        bool(include_hanging_eyelet)
        if include_hanging_eyelet is not None
        else (eff_mode == "diecut_ornament")
    )
    lines: List[str] = []
    if has_text or is_diecut:
        plaque_note = (
            " Programmatic cardstock typography will be welded downstream onto a reserved lower plaque zone—"
            "leave the bottom-center ~18% of the silhouette visually clean, sturdy, and uncluttered, and NEVER "
            "spend a z_plane on a text plaque, ribbon, or banner!"
            if has_text
            else " NEVER invent slogans, labels, ribbons, or decorative word banners."
        )
        role_note = " (NEVER allocate a z_plane role for text, banners, ribbons, or scrolls.)" if for_planner else ""
        lines.append(
            "- ZERO EMBEDDED TEXT, BANNERS, OR TYPOGRAPHY (IRONCLAD): Include ZERO text, letters, numbers, "
            "words, slogans, banners, ribbons, scrolls, plaques, logos, or typography anywhere in the artwork"
            f"{role_note}.{plaque_note}\n"
        )
    if has_eyelet:
        lines.append(
            "- ZERO PAINTED HANGING EYELET / LOOP / STRING (IRONCLAD): Include ZERO hanging holes, eyelet "
            "loops, top rings, ornament tabs, strings, ribbon ties, or keyrings anywhere in the artwork! The "
            "hanging eyelet tab is synthesized programmatically on the backplate downstream—painting an eyelet "
            "causes a broken double eyelet. Keep the top crest solid and clean (even if prior preview feedback "
            "mentioned an eyelet, NEVER paint one into the scene!).\n"
        )
    return "".join(lines)


def _normalize_bbox_1000(raw: Any) -> Optional[List[int]]:
    """Normalize a [ymin, xmin, ymax, xmax] box (0..1000 or 0..1) into clamped integer 0..1000 coordinates."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        vals = [float(v) for v in raw]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in vals):
        return None
    ymin, xmin, ymax, xmax = vals
    if max(vals) <= 1.05 and min(vals) >= -0.05:
        ymin, xmin, ymax, xmax = ymin * 1000.0, xmin * 1000.0, ymax * 1000.0, xmax * 1000.0
    if ymax < ymin:
        ymin, ymax = ymax, ymin
    if xmax < xmin:
        xmin, xmax = xmax, xmin
    iy0 = max(0, min(996, int(round(ymin))))
    ix0 = max(0, min(996, int(round(xmin))))
    iy1 = max(iy0 + 1, min(1000, int(round(ymax))))
    ix1 = max(ix0 + 1, min(1000, int(round(xmax))))
    if (iy1 - iy0) < 4 or (ix1 - ix0) < 4:
        return None
    return [iy0, ix0, iy1, ix1]


def _aperture_geometry_mm(
    frame_shape: str,
    frame_border_mm: float,
    width_mm: float,
    height_mm: float,
) -> Tuple[float, float, float, float, float, float]:
    """Return canonical interior dimensions and arch/oval aperture radii (mm) matching MatFrame."""
    wf = float(width_mm) if (width_mm is not None and math.isfinite(float(width_mm)) and float(width_mm) > 0.0) else 127.0
    hf = float(height_mm) if (height_mm is not None and math.isfinite(float(height_mm)) and float(height_mm) > 0.0) else 177.8
    pad_mm = min(5.0, 0.15 * min(wf, hf))
    in_w_mm = max(10.0, wf - 2.0 * pad_mm)
    in_h_mm = max(10.0, hf - 2.0 * pad_mm)
    in_min = min(in_w_mm, in_h_mm)
    border_f = float(frame_border_mm or 0.0)
    if math.isfinite(border_f) and border_f > 0.0:
        inner_margin = max(0.0, min(border_f, 0.35 * min(wf, hf)) - pad_mm)
    else:
        if frame_shape == "arch":
            base_margin = 7.5 if in_min >= 150.0 else 9.5
            expand = 3.0 if 105.0 <= in_min < 150.0 else 0.0
        elif frame_shape == "scalloped":
            base_margin = 10.0
            expand = 3.6 if 105.0 <= in_min < 150.0 else 0.0
        else:
            base_margin = 10.0
            expand = 1.8 if 105.0 <= in_min < 150.0 else 0.0
        inner_margin = max(2.0, base_margin - expand)
    rx = max(12.0, 0.5 * in_w_mm - inner_margin)
    ry = max(12.0, 0.5 * in_h_mm - inner_margin)
    is_large_sq = in_min >= 150.0
    arch_ry = min(rx, 0.60 * ry) if (is_large_sq or rx >= 0.80 * ry) else rx
    arch_cy = -ry + arch_ry
    return in_w_mm, in_h_mm, rx, ry, arch_ry, arch_cy


def _bbox_clipped_fraction(
    bbox_1000: Sequence[float],
    frame_shape: str,
    geom: Tuple[float, float, float, float, float, float],
    *,
    inset_mm: float = 0.0,
) -> float:
    """Compute exact area fraction of bbox_1000 [ymin, xmin, ymax, xmax] outside the arch or oval aperture."""
    in_w_mm, in_h_mm, rx, ry, arch_ry, _ = geom
    y0, x0, y1, x1 = (float(bbox_1000[0]), float(bbox_1000[1]), float(bbox_1000[2]), float(bbox_1000[3]))
    if y1 <= y0 or x1 <= x0:
        return 0.0
    n_grid = 32
    ys = np.linspace(y0 / 1000.0, y1 / 1000.0, n_grid, endpoint=False) + 0.5 * (y1 - y0) / (1000.0 * n_grid)
    xs = np.linspace(x0 / 1000.0, x1 / 1000.0, n_grid, endpoint=False) + 0.5 * (x1 - x0) / (1000.0 * n_grid)
    gx, gy = np.meshgrid(xs, ys)
    dx_mm = (gx - 0.5) * in_w_mm
    dy_mm = (gy - 0.5) * in_h_mm
    rx_eff = max(6.0, rx - float(inset_mm))
    ry_eff = max(6.0, ry - float(inset_mm))
    if frame_shape == "oval":
        inside = ((dx_mm / rx_eff) ** 2 + (dy_mm / ry_eff) ** 2) <= 1.0
    elif frame_shape == "scalloped":
        ang = np.arctan2(dy_mm, dx_mm)
        ell_r = np.hypot(dx_mm / rx_eff, dy_mm / ry_eff)
        wave = 1.0 + (2.6 / max(min(rx_eff, ry_eff), 10.0)) * np.abs(np.sin(12.0 * ang))
        inside = ell_r <= (0.94 * wave)
    else:
        arch_ry_eff = max(6.0, arch_ry - float(inset_mm))
        arch_cy_eff = -ry_eff + arch_ry_eff
        in_rect = (np.abs(dx_mm) <= rx_eff) & (dy_mm >= arch_cy_eff) & (dy_mm <= ry_eff)
        in_top = (dy_mm < arch_cy_eff) & (
            ((dx_mm / rx_eff) ** 2 + ((dy_mm - arch_cy_eff) / arch_ry_eff) ** 2) <= 1.0
        )
        inside = in_rect | in_top
    return float(1.0 - inside.mean())


def _clamp_bbox_into_aperture(
    bbox_1000: List[int],
    frame_shape: str,
    geom: Tuple[float, float, float, float, float, float],
) -> List[int]:
    """Nudge (and minimally shrink only if oversized) a clipped bbox_1000 cleanly inside the safe aperture."""
    _, in_h_mm, rx, ry, _, arch_cy = geom
    y0, x0, y1, x1 = (float(bbox_1000[0]), float(bbox_1000[1]), float(bbox_1000[2]), float(bbox_1000[3]))
    bh = max(4.0, y1 - y0)
    bw = max(4.0, x1 - x0)
    cy = 0.5 * (y0 + y1)
    cx = 0.5 * (x0 + x1)
    safe_inset = min(2.0, 0.04 * min(rx, ry))

    if frame_shape == "arch":
        spring_y_1000 = 1000.0 * (0.5 + arch_cy / max(in_h_mm, 1.0))
        tx = 500.0
        ty = min(560.0, max(cy + 140.0, spring_y_1000)) if cy < spring_y_1000 else 520.0
    else:
        tx, ty = 500.0, 500.0

    def _box_at(t: float, scale: float = 1.0) -> List[int]:
        ncx = cx + t * (tx - cx)
        ncy = cy + t * (ty - cy)
        hw = 0.5 * bw * scale
        hh = 0.5 * bh * scale
        ry0 = max(0, min(996, int(round(ncy - hh))))
        rx0 = max(0, min(996, int(round(ncx - hw))))
        ry1 = max(ry0 + 4, min(1000, int(round(ncy + hh))))
        rx1 = max(rx0 + 4, min(1000, int(round(ncx + hw))))
        return [ry0, rx0, ry1, rx1]

    def _is_safe(cand: Sequence[float]) -> bool:
        return (
            _bbox_clipped_fraction(cand, frame_shape, geom, inset_mm=0.0) == 0.0
            and _bbox_clipped_fraction(cand, frame_shape, geom, inset_mm=safe_inset) <= 0.01
        )

    cand_full = _box_at(1.0, 1.0)
    if _is_safe(cand_full):
        lo, hi = 0.0, 1.0
        for _ in range(16):
            mid = 0.5 * (lo + hi)
            if _is_safe(_box_at(mid, 1.0)):
                hi = mid
            else:
                lo = mid
        return _box_at(hi, 1.0)
    lo_s, hi_s = 0.20, 1.0
    for _ in range(16):
        mid_s = 0.5 * (lo_s + hi_s)
        if _is_safe(_box_at(1.0, mid_s)):
            lo_s = mid_s
        else:
            hi_s = mid_s
    return _box_at(1.0, lo_s)


def _is_backdrop_hero_entry(entry: Dict[str, Any], bbox_1000: List[int]) -> bool:
    """Return True when a focal_hero entry represents a full-frame sky/water/mat backdrop rather than a subject."""
    if bool(entry.get("is_backdrop")):
        return True
    rkind = str(entry.get("region_kind") or "").strip().lower()
    if rkind in ("sky", "clouds", "water", "backdrop", "background", "base"):
        return True
    area_frac = float((bbox_1000[2] - bbox_1000[0]) * (bbox_1000[3] - bbox_1000[1])) / 1_000_000.0
    if area_frac >= 0.72:
        return True
    label_txt = f"{entry.get('name', '')} {entry.get('role', '')}".lower()
    toks = set(_ROLE_TOKEN_RE.findall(label_txt))
    if toks and toks <= _BACKDROP_ONLY_HERO_TOKENS:
        return True
    return False


_FRAMING_CANOPY_HERO_TOKENS = frozenset({
    "arching", "bough", "boughs", "canopy", "garland", "wreath", "foliage",
    "pine", "holly", "greenery", "trellis", "vine", "vines", "branches",
})


def _is_framing_canopy_hero_entry(entry: Dict[str, Any], bbox_1000: List[int]) -> bool:
    """Return True for wide edge-hugging botanical canopies/garlands meant to wrap an aperture border."""
    y0, x0, y1, x1 = bbox_1000
    bw = x1 - x0
    bh = y1 - y0
    is_top_or_bottom_span = (bw >= 620) and (y0 <= 160 or y1 >= 840)
    is_side_span = (bh >= 620) and (x0 <= 160 or x1 >= 840)
    if not (is_top_or_bottom_span or is_side_span):
        return False
    label_txt = f"{entry.get('name', '')} {entry.get('role', '')}".lower()
    toks = set(_ROLE_TOKEN_RE.findall(label_txt))
    return bool(toks & _FRAMING_CANOPY_HERO_TOKENS)


def _extract_hero_entries_from_plan(plan_dict: Dict[str, Any]) -> Tuple[List[Tuple[int, Dict[str, Any]]], str]:
    """Locate focal hero dicts carrying bbox_1000 from plan_dict (or nested raw_plan / peeler_meta)."""
    candidates: List[Tuple[str, Any]] = [
        ("focal_heroes", plan_dict.get("focal_heroes")),
    ]
    raw_inner = plan_dict.get("raw_plan")
    if isinstance(raw_inner, dict):
        candidates.append(("raw_plan.focal_heroes", raw_inner.get("focal_heroes")))
    pmeta = plan_dict.get("peeler_meta")
    if isinstance(pmeta, dict):
        candidates.append(("peeler_meta.hero_summaries", pmeta.get("hero_summaries")))
    if isinstance(raw_inner, dict) and isinstance(raw_inner.get("peeler_meta"), dict):
        candidates.append(("raw_plan.peeler_meta.hero_summaries", raw_inner["peeler_meta"].get("hero_summaries")))
    candidates.append(("focal_subjects", plan_dict.get("focal_subjects")))
    candidates.append(("z_planes", plan_dict.get("z_planes")))

    for source_key, seq in candidates:
        if not isinstance(seq, list) or not seq:
            continue
        found: List[Tuple[int, Dict[str, Any]]] = []
        for idx, item in enumerate(seq):
            if isinstance(item, dict) and item.get("bbox_1000") is not None:
                if source_key == "z_planes" and (
                    int(item.get("z_idx", idx)) == 0
                    or str(item.get("anchor_mode", "")).strip().lower() == "base_full"
                ):
                    continue
                found.append((idx, item))
        if found:
            return found, source_key
    return [], ""


def _check_aperture_hero_clipping(
    plan_dict: Dict[str, Any],
    frame_shape: Optional[str],
    frame_border_mm: float = 0.0,
    width_mm: float = 127.0,
    height_mm: float = 177.8,
) -> Dict[str, Any]:
    """Compute exact geometric fraction of each non-backdrop focal_hero bbox outside an arch, oval, or scalloped aperture."""
    sh = str(frame_shape or "").strip().lower()
    if sh not in ("arch", "oval", "scalloped") or not isinstance(plan_dict, dict):
        return {
            "frame_shape": sh or "none",
            "threshold": APERTURE_CLIPPING_THRESHOLD,
            "any_clipped": False,
            "max_clipped_frac": 0.0,
            "heroes": [],
            "clipped_heroes": [],
            "warning": "",
            "source": "",
        }
    geom = _aperture_geometry_mm(sh, frame_border_mm, width_mm, height_mm)
    entries, source_key = _extract_hero_entries_from_plan(plan_dict)
    heroes_report: List[Dict[str, Any]] = []
    clipped_heroes: List[Dict[str, Any]] = []
    max_frac = 0.0
    for idx, entry in entries:
        bbox = _normalize_bbox_1000(entry.get("bbox_1000"))
        if (
            bbox is None
            or _is_backdrop_hero_entry(entry, bbox)
            or _is_framing_canopy_hero_entry(entry, bbox)
        ):
            continue
        frac = _bbox_clipped_fraction(bbox, sh, geom, inset_mm=0.0)
        max_frac = max(max_frac, frac)
        is_clipped = frac > APERTURE_CLIPPING_THRESHOLD
        clamped = _clamp_bbox_into_aperture(bbox, sh, geom) if is_clipped else list(bbox)
        post_frac = _bbox_clipped_fraction(clamped, sh, geom, inset_mm=0.0) if is_clipped else frac
        row = {
            "index": idx,
            "name": str(entry.get("name") or entry.get("role") or f"hero_{idx}").strip(),
            "bbox_1000": bbox,
            "clipped_frac": round(frac, 4),
            "clipped": is_clipped,
            "clamped_bbox_1000": clamped,
            "clamped_clipped_frac": round(post_frac, 4),
        }
        heroes_report.append(row)
        if is_clipped:
            clipped_heroes.append(row)
    return {
        "frame_shape": sh,
        "threshold": APERTURE_CLIPPING_THRESHOLD,
        "any_clipped": bool(clipped_heroes),
        "max_clipped_frac": round(max_frac, 4),
        "heroes": heroes_report,
        "clipped_heroes": clipped_heroes,
        "warning": _APERTURE_CLIP_WARNINGS[sh] if clipped_heroes else "",
        "source": source_key,
    }


def _sanitize_overloaded_bg_fg_planes(
    enforced: List[Dict[str, Any]],
    is_diecut: bool,
    active_frame_shape: str = "none",
) -> List[str]:
    """Strip overloaded sky/foreground roles and return single-band depth, silhouette-separation, and frame guards."""
    if len(enforced) < 3:
        return []
    guards: List[str] = []
    has_active_frame = (not is_diecut) and str(active_frame_shape or "").strip().lower() in _ACTIVE_FRAME_SHAPES

    for p in enforced:
        z = int(p.get("z_idx", 0))
        role_raw = str(p.get("role") or "").strip()
        if not role_raw:
            continue
        toks = set(_ROLE_TOKEN_RE.findall(role_raw.lower()))

        # 1. Never overload background sky/clouds with foreground subject roofs/spires/turret crowns (e.g. castle spires + starry clouds).
        if (toks & _CLOUD_SKY_ROLE_TOKENS) and (toks & _FG_ROOF_SPIRE_OVERLOAD_TOKENS):
            parts = [seg.strip(" _-") for seg in _COMPOUND_ROLE_SPLIT_RE.split(role_raw) if seg.strip(" _-")]
            sky_parts = [
                seg for seg in parts
                if not (set(_ROLE_TOKEN_RE.findall(seg.lower())) & _FG_ROOF_SPIRE_OVERLOAD_TOKENS)
            ]
            if sky_parts and len(sky_parts) < len(parts):
                cleaned = "_and_".join(sky_parts)[:64]
            else:
                kept_words = [
                    w for w in re.split(r"[\s_-]+", role_raw)
                    if w and w.lower() not in _FG_ROOF_SPIRE_OVERLOAD_TOKENS
                ]
                cleaned = "_".join(kept_words)[:64] if kept_words else role_raw
            p["role"] = cleaned or role_raw
            guards.append(
                f"Distinct foreground silhouette swatch: keep {p['swatch_name']} (z={z}) strictly for background "
                f"{p['role']}; paint foreground spires, turrets, roofs, and crowns exclusively in a distinct "
                "contrasting higher-z foreground swatch!"
            )
            toks = set(_ROLE_TOKEN_RE.findall(p["role"].lower()))

        # 2. Strip redundant inner decorative frame/border role phrasing whenever a physical MatFrame is active.
        if has_active_frame and (toks & _INNER_BORDER_ROLE_TOKENS) and z >= 1:
            parts = [seg.strip(" _-") for seg in _COMPOUND_ROLE_SPLIT_RE.split(p["role"]) if seg.strip(" _-")]
            scene_parts = [
                seg for seg in parts
                if not (set(_ROLE_TOKEN_RE.findall(seg.lower())) & _INNER_BORDER_ROLE_TOKENS)
            ]
            if scene_parts and len(scene_parts) < len(parts):
                p["role"] = "_and_".join(scene_parts)[:64]
            guards.append(
                f"No redundant inner decorative border on {p['swatch_name']} (z={z}): physical 3-layer MatFrame "
                "supplies the frame; reserve this swatch strictly for scene artwork and focal applique details."
            )
            toks = set(_ROLE_TOKEN_RE.findall(p["role"].lower()))

        if is_diecut or len(enforced) < 4:
            continue

        has_beam_hero_overload = bool(toks & _BG_BEAM_OVERLOAD_TOKENS) and bool(toks & _FG_HERO_OVERLOAD_TOKENS)
        has_cloud_earth_overload = bool(toks & {"cloud", "clouds", "sky"}) and bool(toks & _FG_EARTH_OVERLOAD_TOKENS)
        if z >= 2 and (has_beam_hero_overload or has_cloud_earth_overload):
            parts = [seg.strip(" _-") for seg in _COMPOUND_ROLE_SPLIT_RE.split(p["role"]) if seg.strip(" _-")]
            fg_union = _FG_HERO_OVERLOAD_TOKENS | _FG_EARTH_OVERLOAD_TOKENS
            fg_parts = [
                seg for seg in parts
                if not (set(_ROLE_TOKEN_RE.findall(seg.lower())) & _BG_SKY_OVERLOAD_TOKENS)
                or (set(_ROLE_TOKEN_RE.findall(seg.lower())) & fg_union)
            ]
            if fg_parts and len(fg_parts) < len(parts):
                cleaned = "_and_".join(fg_parts)[:64]
            else:
                strip_tokens = _BG_BEAM_OVERLOAD_TOKENS | ({"cloud", "clouds", "sky"} if has_cloud_earth_overload else set())
                kept_words = [
                    w for w in re.split(r"[\s_-]+", p["role"])
                    if w and w.lower() not in strip_tokens
                ]
                cleaned = "_".join(kept_words)[:64] if kept_words else p["role"]
            p["role"] = cleaned or p["role"]
            if has_cloud_earth_overload:
                guards.append(
                    f"Single depth band for {p['swatch_name']} (z={z}): keep strictly on foreground {p['role']}; "
                    "never assign this foreground earth/cliff swatch to upper sky clouds or distant sky bands."
                )
            else:
                guards.append(
                    f"Single depth band for {p['swatch_name']} (z={z}): keep strictly on foreground {p['role']}; "
                    "never paint distant background sky or sunburst beams in this foreground swatch."
                )
        elif z == 1 and (toks & _BG_SKY_OVERLOAD_TOKENS) and (toks & {"pedestal", "foreground", "hero"}):
            guards.append(
                f"Single depth band for {p['swatch_name']} (z=1): confine strictly to distant background sky/sunburst "
                "without overloading onto foreground hero objects."
            )

        # 2b. Never let continuous terrain/river/mesa sheets become multipiece_applique (causes missing rivers & depth collapse!).
        terrain_toks = {"river", "valley", "canyon", "mesa", "mesas", "cliff", "cliffs", "terrain", "horizon", "ridge", "ridges", "hills"}
        hero_float_toks = {"balloon", "balloons", "pattern", "patterns", "bird", "birds", "butterfly", "butterflies", "lantern", "lanterns"}
        if (not is_diecut) and z >= 1 and (toks & terrain_toks):
            if z < len(enforced) - 1 and (bool(p.get("allow_multipiece", False)) or p.get("anchor_mode") == "multipiece_applique"):
                p["anchor_mode"] = "frame_anchored"
                p["allow_multipiece"] = False
            if z < len(enforced) - 1 and (toks & hero_float_toks):
                parts = [seg.strip(" _-") for seg in _COMPOUND_ROLE_SPLIT_RE.split(p["role"]) if seg.strip(" _-")]
                keep_parts = [
                    seg for seg in parts
                    if not (set(_ROLE_TOKEN_RE.findall(seg.lower())) & hero_float_toks)
                ]
                if keep_parts and len(keep_parts) < len(parts):
                    p["role"] = "_and_".join(keep_parts)[:64]
                guards.append(
                    f"Single continuous terrain band for {p['swatch_name']} (z={z}): keep strictly for continuous "
                    f"frame-anchored {p['role']} (NEVER cut floating sky balloon/hero accents from this terrain plane, "
                    "and NEVER punch lower rivers/valleys down to z=0/z=1 sky backing!)."
                )

    # 3. Guard against deeper midground pine/tree planes being painted in front of higher-z bridges/viaducts/cliffs.
    if not is_diecut and len(enforced) >= 4:
        struct_z = [
            int(p.get("z_idx", 0))
            for p in enforced
            if set(_ROLE_TOKEN_RE.findall(str(p.get("role") or "").lower())) & _MIDGROUND_STRUCTURE_ROLE_TOKENS
        ]
        if struct_z:
            max_struct_z = max(struct_z)
            tree_planes = [
                p for p in enforced
                if set(_ROLE_TOKEN_RE.findall(str(p.get("role") or "").lower())) & _TREE_FOLIAGE_ROLE_TOKENS
            ]
            has_fg_tree = any(int(p.get("z_idx", 0)) > max_struct_z for p in tree_planes)
            if not has_fg_tree:
                for tp in tree_planes:
                    tz = int(tp.get("z_idx", 0))
                    if tz < max_struct_z:
                        guards.append(
                            f"Strict tree z-order for {tp['swatch_name']} (z={tz}): keep these deeper pines/trees "
                            f"strictly BEHIND higher-z viaducts/bridges/cliffs (z={max_struct_z}); NEVER paint "
                            "foreground framing trees overlapping in front of the bridge or cliffs in this deeper swatch!"
                        )
                        break

    return guards

_LATITUDE_BRIEFS: Dict[str, str] = {
    "faithful": (
        "Preserve the original composition, proportions, and recognizable landmarks closely; "
        "only simplify micro-textures and un-cuttable noise into crisp cardstock shapes."
    ),
    "balanced": (
        "Re-stage the scene as an iconic paper-cut illustration with gentle heroic focal scale (+15-25%), "
        "stepped sky/landscape bands, backed-through glowing windows/stars, and clear cut-vs-pen division of labor."
    ),
    "bold": (
        "Deliver a theatrical, poster-bold cardstock adaptation with oversized heroic focal silhouettes, "
        "dramatic graphic simplification, high-contrast storytelling planes, and zero background clutter."
    ),
}


def pick_gemini_aspect_ratio(w_mm: float, h_mm: float) -> str:
    """Map physical width/height in mm to the closest supported Gemini imageConfig.aspectRatio."""
    wf, hf = float(w_mm), float(h_mm)
    if not (math.isfinite(wf) and math.isfinite(hf) and wf > 0.0 and hf > 0.0):
        raise ValueError(f"Dimensions must be finite positive numbers (got {w_mm!r}x{h_mm!r}).")
    target = wf / hf
    best_label = "1:1"
    best_err = float("inf")
    for label, ratio in GEMINI_ASPECT_RATIOS:
        err = abs(math.log(target / ratio))
        if err < best_err - 1e-12:
            best_err = err
            best_label = label
    return best_label


def _normalize_hex(raw: str) -> Optional[str]:
    """Return canonical uppercase '#RRGGBB' string or None if invalid."""
    if not isinstance(raw, str):
        return None
    m = _HEX_RE.match(raw.strip())
    return f"#{m.group(1).upper()}" if m else None


def _hex_to_rgb(hx: str) -> Tuple[int, int, int]:
    h = hx.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _hex_to_lab(hx: str) -> np.ndarray:
    r, g, b = _hex_to_rgb(hx)
    arr = np.array([[[r, g, b]]], dtype=np.uint8)
    return rgb_to_true_lab(arr)[0, 0].astype(np.float32)


def delta_e_hex(hex_a: str, hex_b: str) -> float:
    """Return CIE76 Lab Delta-E distance between two hex colors."""
    return float(np.linalg.norm(_hex_to_lab(hex_a) - _hex_to_lab(hex_b)))


def _is_warm_luminous_swatch(hx: str) -> bool:
    """Return True for warm luminous glow swatches (Marigold, Honey Gold, Buttercream, Pale Butter, Lemon Yellow)."""
    lab = _hex_to_lab(hx)
    return bool(float(lab[0]) >= 62.0 and float(lab[2]) >= 22.0 and float(lab[1]) >= -8.0)


def _promote_luminous_glow_to_z0(
    enforced: List[Dict[str, Any]],
    *,
    is_diecut: bool,
    default_anchor: str,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Promote warm luminous multi-flame/window/star glow swatches to full-bleed z=0 (L00) on framed shadowboxes."""
    if is_diecut or len(enforced) < 3:
        return enforced, []
    if _is_warm_luminous_swatch(str(enforced[0].get("swatch_hex") or "#000000")):
        return enforced, []

    best_idx: Optional[int] = None
    best_key: Tuple[int, int, int] = (9, 9, 999)
    for i in range(1, len(enforced)):
        p = enforced[i]
        hx = str(p.get("swatch_hex") or "")
        if not _is_warm_luminous_swatch(hx):
            continue
        role_s = str(p.get("role") or "")
        if not _GLOW_ROLE_RE.search(role_s):
            continue
        is_unambiguous = bool(_UNAMBIGUOUS_EMITTER_RE.search(role_s))
        if (not is_unambiguous) and _GLOW_FG_OVERLAY_EXCLUSION_RE.search(role_s):
            continue
        is_bw = 0 if str(p.get("anchor_mode") or "").strip().lower() == "backed_window" else 1
        key = (0 if is_unambiguous else 1, is_bw, i)
        if key < best_key:
            best_key = key
            best_idx = i

    if best_idx is None:
        return enforced, []

    glow_plane = dict(enforced[best_idx])
    rest = [dict(p) for idx, p in enumerate(enforced) if idx != best_idx]
    cand = [glow_plane] + rest
    if not all(
        delta_e_hex(cand[k - 1]["swatch_hex"], cand[k]["swatch_hex"]) >= MIN_ADJACENT_DE
        for k in range(1, len(cand))
    ):
        return enforced, []

    cand[0]["anchor_mode"] = "base_full"
    cand[0]["allow_multipiece"] = False
    if cand[1].get("anchor_mode") == "base_full":
        cand[1]["anchor_mode"] = default_anchor
        cand[1]["allow_multipiece"] = False
    guard = (
        f"Luminous glow lock: promoted warm luminous swatch {cand[0]['swatch_name']} "
        f"({cand[0]['swatch_hex']}) from z={best_idx} to full-bleed z=0 (L00) so all hearth fires, "
        "candle flames, glowing windows, and stars shine through upper negative cutouts with 1 piece per layer."
    )
    return cand, [guard]


def _all_known_swatches() -> List[Tuple[str, str]]:
    """Return deduplicated (name, #HEX) entries across CARDSTOCK_72 and CARDSTOCK_PACKS."""
    seen: set[str] = set()
    out: List[Tuple[str, str]] = []
    for name, hx in CARDSTOCK_72:
        nh = _normalize_hex(hx)
        if nh and nh not in seen:
            seen.add(nh)
            out.append((name, nh))
    for entries in CARDSTOCK_PACKS.values():
        for name, hx in entries:
            nh = _normalize_hex(hx)
            if nh and nh not in seen:
                seen.add(nh)
                out.append((name.replace("_", " "), nh))
    return out


_KNOWN_SWATCHES: List[Tuple[str, str]] = _all_known_swatches()
_KNOWN_LABS: np.ndarray = np.stack([_hex_to_lab(hx) for _, hx in _KNOWN_SWATCHES], axis=0)


def _nearest_swatch_name(hx: str) -> str:
    """Return exact known cardstock name for hex, or a concise custom label referencing the closest swatch."""
    for name, known_hx in _KNOWN_SWATCHES:
        if known_hx == hx:
            return name
    lab = _hex_to_lab(hx)
    idx = int(np.argmin(np.linalg.norm(_KNOWN_LABS - lab[None, :], axis=1)))
    return f"Custom {hx} ({_KNOWN_SWATCHES[idx][0]})"


def _resolve_swatch_catalog(
    pack_theme: str,
    custom_palette: Optional[Sequence[str]],
    palette_locked: Optional[bool] = None,
) -> Tuple[List[Tuple[str, str]], bool]:
    """Resolve active (name, #HEX) swatch catalog and whether palette is strictly user-locked."""
    if custom_palette:
        by_norm_name: Dict[str, Tuple[str, str]] = {}
        for n, hx in _KNOWN_SWATCHES:
            by_norm_name.setdefault(re.sub(r"[\s_-]+", " ", n.strip().lower()), (n, hx))
        resolved: List[Tuple[str, str]] = []
        seen_hex: set[str] = set()
        for raw_item in custom_palette:
            if not isinstance(raw_item, str) or not raw_item.strip():
                continue
            item = raw_item.strip()
            nh = _normalize_hex(item)
            if nh is not None:
                if nh not in seen_hex:
                    seen_hex.add(nh)
                    resolved.append((_nearest_swatch_name(nh), nh))
                continue
            key = re.sub(r"[\s_-]+", " ", item.lower())
            if key in by_norm_name:
                nm, hx = by_norm_name[key]
                if hx not in seen_hex:
                    seen_hex.add(hx)
                    resolved.append((nm, hx))
        if len(resolved) < 2:
            raise ValueError(
                "custom_palette must contain at least 2 distinct valid hex colors or recognized cardstock swatch names."
            )
        eff_lock = True if palette_locked is None else bool(palette_locked)
        return resolved, eff_lock

    if pack_theme in CARDSTOCK_PACKS:
        pack_cat = [(n.replace("_", " "), _normalize_hex(hx) or hx.upper()) for n, hx in CARDSTOCK_PACKS[pack_theme]]
        return pack_cat, False

    return [(n, _normalize_hex(hx) or hx.upper()) for n, hx in CARDSTOCK_72], False


def _validate_api_key(api_key: str) -> str:
    clean = (api_key or "").strip()
    if not _API_KEY_RE.match(clean):
        raise ValueError("Invalid Gemini API key format (must be printable ASCII without whitespace).")
    return clean


def _to_uint8_rgb(img_rgb: np.ndarray) -> np.ndarray:
    """Normalize an HxWx3+ numpy image (uint8, float [0,1], or float [0,255]) into contiguous uint8 RGB."""
    arr = np.asarray(img_rgb)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError("img_rgb must be an HxWx3 RGB numpy array.")
    rgb = arr[:, :, :3]
    if rgb.dtype == np.uint8:
        return np.ascontiguousarray(rgb)
    f = rgb.astype(np.float32)
    if f.size > 0 and float(np.nanmax(f)) <= 1.0 and float(np.nanmin(f)) >= 0.0:
        f = f * 255.0
    f = np.nan_to_num(f, nan=0.0, posinf=255.0, neginf=0.0)
    return np.ascontiguousarray(np.clip(np.round(f), 0.0, 255.0).astype(np.uint8))


def _encode_rgb_jpeg_b64(img_rgb: np.ndarray, max_side: int = 768) -> str:
    """Encode an RGB image array as base64 JPEG resized within max_side."""
    rgb_u8 = _to_uint8_rgb(img_rgb)
    h, w = rgb_u8.shape[:2]
    scale = min(1.0, float(max_side) / float(max(h, w, 1)))
    if scale < 1.0:
        nw = max(16, int(round(w * scale)))
        nh = max(16, int(round(h * scale)))
        arr = cv2.resize(rgb_u8, (nw, nh), interpolation=cv2.INTER_AREA)
    else:
        arr = rgb_u8
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Parse a JSON object from raw or markdown-fenced Gemini text output."""
    txt = (raw_text or "").strip()
    if not txt:
        raise UpstreamProviderError("Gemini Director returned an empty response.")
    m = _JSON_FENCE_RE.search(txt)
    if m:
        txt = m.group(1)
    try:
        parsed = json.loads(txt)
    except json.JSONDecodeError:
        start = txt.find("{")
        end = txt.rfind("}")
        if start < 0 or end <= start:
            raise UpstreamProviderError("Gemini Director returned non-JSON output.") from None
        try:
            parsed = json.loads(txt[start:end + 1])
        except json.JSONDecodeError:
            raise UpstreamProviderError("Gemini Director returned malformed JSON.") from None
    if not isinstance(parsed, dict):
        raise UpstreamProviderError("Gemini Director JSON payload must be an object.")
    return parsed


def _reorder_for_adjacent_de(
    planes: List[Dict[str, Any]],
    min_de: float = MIN_ADJACENT_DE,
) -> List[Dict[str, Any]]:
    """Reorder planes fast (memoized DFS + greedy fallback) so adjacent CIE Lab Delta-E >= min_de."""
    n = len(planes)
    if n <= 2:
        return list(planes)

    labs = [_hex_to_lab(p["swatch_hex"]) for p in planes]
    dmat = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(n):
            dmat[i, j] = float(np.linalg.norm(labs[i] - labs[j]))

    if all(float(dmat[i - 1, i]) >= min_de for i in range(1, n)):
        return list(planes)

    # Phase 1: Exact Hamiltonian path search with strict >= min_de edges and (last, mask) dead-state memoization.
    # Try keeping z=0 fixed first, then other starts. Guaranteed polynomial/fast even when no exact path exists.
    full_mask = (1 << n) - 1
    dead: set[Tuple[int, int]] = set()
    budget = [60_000]
    found: Optional[List[int]] = None

    def _dfs(last: int, used_mask: int, path: List[int]) -> bool:
        nonlocal found
        if used_mask == full_mask:
            found = list(path)
            return True
        if budget[0] <= 0:
            return False
        state = (last, used_mask)
        if state in dead:
            return False
        budget[0] -= 1
        step = len(path)
        cands = [j for j in range(n) if not (used_mask & (1 << j)) and float(dmat[last, j]) >= min_de]
        cands.sort(key=lambda j: (abs(j - step), -float(dmat[last, j])))
        for j in cands:
            path.append(j)
            if _dfs(j, used_mask | (1 << j), path):
                return True
            path.pop()
        dead.add(state)
        return False

    for start in range(n):
        if _dfs(start, 1 << start, [start]):
            break
        if budget[0] <= 0:
            break

    if found is not None:
        return [planes[i] for i in found]

    # Phase 2: No exact >= min_de ordering exists — pick deterministic greedy ordering maximizing worst adjacent step.
    best_order: Optional[List[int]] = None
    best_key: Tuple[float, float, int] = (-1.0, -1.0, -10**9)
    for start in range(n):
        order = [start]
        rem = [j for j in range(n) if j != start]
        cur_min = float("inf")
        total_de = 0.0
        while rem:
            last = order[-1]
            # Prefer valid >= min_de step closest to original position, else largest available Delta-E
            nxt = max(
                rem,
                key=lambda j: (
                    1 if float(dmat[last, j]) >= min_de else 0,
                    float(dmat[last, j]),
                    -abs(j - len(order)),
                ),
            )
            step_d = float(dmat[last, nxt])
            cur_min = min(cur_min, step_d)
            total_de += step_d
            order.append(nxt)
            rem.remove(nxt)
        disp_pen = -sum(abs(idx - pos) for pos, idx in enumerate(order))
        key = (round(cur_min, 4), round(total_de, 4), disp_pen)
        if key > best_key:
            best_key = key
            best_order = order

    return [planes[i] for i in best_order] if best_order is not None else list(planes)


def _coerce_str_list(val: Any, max_items: int) -> List[str]:
    """Coerce a list/tuple/single string from LLM JSON into a clean bounded list of non-empty strings."""
    if isinstance(val, str):
        s = val.strip()
        return [s] if s else []
    if isinstance(val, (list, tuple)):
        return [str(x).strip() for x in val if x is not None and str(x).strip()][:max_items]
    return []


def _parse_finite_float(val: Any, default: float, lo: float, hi: float) -> float:
    """Safely parse a finite float (handling None, numeric strings like '0.4mm', and NaN/Inf)."""
    if val is None or isinstance(val, bool):
        return default
    if isinstance(val, str):
        m = re.search(r"[-+]?\d+(?:\.\d+)?", val)
        if not m:
            return default
        val = m.group(0)
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(f):
        return default
    return max(lo, min(hi, f))


def _parse_plane_idx(val: Any, n_planes: int) -> int:
    """Safely parse a 0-based plane index clamped to [0, max(0, n_planes - 1)]."""
    hi = max(0, n_planes - 1)
    if val is None or isinstance(val, bool):
        return hi
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return hi
        try:
            f = float(s)
        except ValueError:
            return hi
    elif isinstance(val, (int, float)):
        f = float(val)
    else:
        return hi
    if not math.isfinite(f):
        return hi
    return max(0, min(hi, int(round(f))))


def _validate_and_enforce_plan(
    raw_plan: Dict[str, Any],
    *,
    catalog: List[Tuple[str, str]],
    palette_locked: bool,
    max_layers: int,
    mode: str,
    adaptation_latitude: str,
    allow_multipiece_applique: bool,
    enable_pen_accents: bool = False,
    iterative_notes: str,
    engine_used: str,
    frame_shape: Optional[str] = None,
    frame_border_mm: float = 0.0,
    w_mm: Optional[float] = None,
    h_mm: Optional[float] = None,
    custom_text: Optional[str] = None,
    include_hanging_eyelet: Optional[bool] = None,
    style_profile: str = "classic",
) -> Dict[str, Any]:
    """Deterministically enforce all schema, swatch uniqueness, Delta-E >= 12 (or 4.5 intra-ramp in contour_relief), and topology invariants."""
    eff_style = str(style_profile or raw_plan.get("style_profile") or "classic").strip().lower()
    if eff_style not in VALID_STYLE_PROFILES:
        eff_style = "classic"
    eff_mode = str(mode or "shadowbox_framed").strip()
    is_diecut = eff_mode in ("diecut_ornament", "diecut_cake_topper")
    default_anchor = "centered_foam_hero" if is_diecut else "frame_anchored"
    cap = max(2, int(max_layers)) if palette_locked else max(2, min(int(max_layers), len(catalog)))
    cat_labs = np.stack([_hex_to_lab(hx) for _, hx in catalog], axis=0)
    cat_by_hex = {hx: name for name, hx in catalog}
    cat_by_norm_name: Dict[str, Tuple[str, str]] = {}
    for nm, hx in catalog:
        cat_by_norm_name.setdefault(re.sub(r"[\s_-]+", " ", nm.strip().lower()), (nm, hx))

    _cool_winter_white_re = re.compile(
        r"(?:^|[_\W])(snow|snowy|snowbank|snowbanks|snowdrift|snowdrifts|snow_terrace|frost|frosty|glacier|glacial|ice|icy|icicle|blizzard|winter_white"
        r"|stone|arch|archway|voussoir|voussoirs|tracery|pillar|pillars|column|columns|cathedral|masonry|mortar|limestone|granite|slate)(?:$|[_\W])",
        re.IGNORECASE,
    )

    def _is_pink_or_peach_swatch(hx_val: Optional[str]) -> bool:
        if not hx_val:
            return False
        lab_v = _hex_to_lab(hx_val)
        l_v, a_v, b_v = float(lab_v[0]), float(lab_v[1]), float(lab_v[2])
        return bool(
            l_v >= 62.0
            and (a_v >= 4.0 or (a_v >= 2.6 and a_v > 0.60 * max(0.0, b_v)))
        )

    def _pick_catalog_swatch(
        target_hex: Optional[str],
        used_hexes: set[str],
        prev_hex: Optional[str],
        enforce_prev_de: bool = True,
        min_pairwise_de: float = 0.0,
        min_adj_de: float = MIN_ADJACENT_DE,
        avoid_pink: bool = False,
    ) -> Optional[Tuple[str, str]]:
        target_lab = _hex_to_lab(target_hex) if target_hex else np.array([50.0, 0.0, 0.0], dtype=np.float32)
        if avoid_pink and float(target_lab[1]) > 1.5:
            target_lab = np.array([max(86.0, float(target_lab[0])), -1.5, min(4.0, float(target_lab[2]))], dtype=np.float32)
        dists = np.linalg.norm(cat_labs - target_lab[None, :], axis=1)
        if avoid_pink:
            for i_cat, (_nm_c, hx_c) in enumerate(catalog):
                if _is_pink_or_peach_swatch(hx_c):
                    dists[i_cat] += 80.0
        order = np.argsort(dists)
        prev_lab = _hex_to_lab(prev_hex) if (enforce_prev_de and prev_hex) else None
        used_labs = [_hex_to_lab(uh) for uh in used_hexes] if (min_pairwise_de > 0.0 and used_hexes) else []
        thresholds = (
            [min_pairwise_de, 15.0, min_adj_de]
            if min_pairwise_de > min_adj_de
            else [min_pairwise_de]
        )
        for thr in thresholds:
            for idx in order:
                nm, hx = catalog[int(idx)]
                if hx in used_hexes:
                    continue
                cand_lab = cat_labs[int(idx)]
                if prev_lab is not None and float(np.linalg.norm(cand_lab - prev_lab)) < float(min_adj_de):
                    continue
                if thr > 0.0 and used_labs:
                    if min(float(np.linalg.norm(cand_lab - ul)) for ul in used_labs) < thr:
                        continue
                return nm, hx
        return None

    def _canonical_ramp_family(ramp_val: Optional[str], role_txt: str) -> Optional[str]:
        if eff_style != "contour_relief":
            return ramp_val
        r_l = f"{ramp_val or ''} {role_txt or ''}".lower()
        if any(tok in r_l for tok in ("snow", "frost", "drift", "glacier")):
            return "snow_terrace"
        if any(tok in r_l for tok in ("pine", "evergreen", "spruce", "bough", "forest")):
            return "evergreen_depth"
        if any(tok in r_l for tok in ("aurora", "sky")):
            return "aurora_sky"
        if any(tok in r_l for tok in ("mountain", "peak", "ridge", "alpine")):
            return "alpine_mountains"
        return ramp_val

    raw_planes = raw_plan.get("z_planes") if isinstance(raw_plan.get("z_planes"), list) else []
    enforced: List[Dict[str, Any]] = []
    used: set[str] = set()
    valid_finishes = frozenset(VALID_PAPER_FINISHES)
    _finish_aliases = {
        "metallic": "metallic_foil",
        "foil": "metallic_foil",
        "sparkling": "shimmer",
        "satin": "shimmer",
    }

    for idx, item in enumerate(raw_planes):
        if len(enforced) >= cap:
            break
        if not isinstance(item, dict):
            continue
        req_hex = _normalize_hex(str(item.get("swatch_hex") or ""))
        if req_hex is None:
            nm_key = re.sub(r"[\s_-]+", " ", str(item.get("swatch_name") or "").strip().lower())
            if nm_key in cat_by_norm_name:
                req_hex = cat_by_norm_name[nm_key][1]
        prev_hex = enforced[-1]["swatch_hex"] if enforced else None
        role_raw = str(item.get("role") or f"plane_{idx}").strip()[:64]
        role_low = role_raw.lower()
        item_ramp = _canonical_ramp_family(str(item.get("ramp_group") or "").strip()[:48] or None, role_low)
        prev_ramp = enforced[-1].get("ramp_group") if enforced else None
        in_shared_ramp = bool(eff_style == "contour_relief" and item_ramp and prev_ramp and item_ramp == prev_ramp)
        shares_any_ramp = bool(
            eff_style == "contour_relief"
            and item_ramp
            and any(e.get("ramp_group") == item_ramp for e in enforced)
        )
        avoid_pink_snow = bool(_cool_winter_white_re.search(f"{role_low} {item_ramp or ''}"))
        ramp_min_de = float(RAMP_INTRA_MIN_DE) + 1.1
        eff_adj_de = ramp_min_de if in_shared_ramp else float(MIN_ADJACENT_DE)

        chosen: Optional[Tuple[str, str]] = None
        if palette_locked:
            # Preserve exact (role, swatch_hex) pairing strictly inside custom_palette; repeat on non-adjacent planes when needed.
            if req_hex and req_hex in cat_by_hex:
                adj_ok = prev_hex is None or (req_hex != prev_hex and delta_e_hex(prev_hex, req_hex) >= eff_adj_de)
                if adj_ok:
                    chosen = (cat_by_hex[req_hex], req_hex)
            if chosen is None:
                chosen = _pick_catalog_swatch(req_hex, used, prev_hex, enforce_prev_de=True, min_adj_de=eff_adj_de)
            if chosen is None:
                chosen = _pick_catalog_swatch(req_hex, used, None, enforce_prev_de=False, min_adj_de=eff_adj_de)
            if chosen is None and len(catalog) >= 2:
                target_lab = _hex_to_lab(req_hex) if req_hex else np.array([50.0, 0.0, 0.0], dtype=np.float32)
                order_r = np.argsort(np.linalg.norm(cat_labs - target_lab[None, :], axis=1))
                for idx_r in order_r:
                    nm_r, hx_r = catalog[int(idx_r)]
                    if prev_hex is None or (hx_r != prev_hex and delta_e_hex(prev_hex, hx_r) >= eff_adj_de):
                        chosen = (nm_r, hx_r)
                        break
                if chosen is None:
                    for idx_r in order_r:
                        nm_r, hx_r = catalog[int(idx_r)]
                        if hx_r != prev_hex:
                            chosen = (nm_r, hx_r)
                            break
        else:
            if in_shared_ramp or shares_any_ramp:
                min_pw_target = ramp_min_de
            else:
                min_pw_target = MIN_PAIRWISE_DE if len(catalog) >= 12 and eff_style != "contour_relief" else eff_adj_de
            if req_hex and req_hex in cat_by_hex and req_hex not in used and not (avoid_pink_snow and _is_pink_or_peach_swatch(req_hex)):
                adj_ok = prev_hex is None or delta_e_hex(prev_hex, req_hex) >= eff_adj_de
                pw_ok = all(
                    delta_e_hex(e_p["swatch_hex"], req_hex) >= (
                        ramp_min_de
                        if (shares_any_ramp and e_p.get("ramp_group") == item_ramp)
                        else min_pw_target
                    )
                    for e_p in enforced
                )
                if adj_ok and pw_ok:
                    chosen = (cat_by_hex[req_hex], req_hex)
            if chosen is None:
                chosen = _pick_catalog_swatch(
                    req_hex, used, prev_hex, enforce_prev_de=True, min_pairwise_de=min_pw_target, min_adj_de=eff_adj_de,
                    avoid_pink=avoid_pink_snow,
                )
        if chosen is None:
            continue

        sw_name, sw_hex = chosen
        used.add(sw_hex)
        raw_anchor = str(item.get("anchor_mode", default_anchor)).strip().lower()
        if raw_anchor not in VALID_ANCHOR_MODES:
            raw_anchor = default_anchor
        orig_z_val = (
            _parse_plane_idx(item.get("z_idx"), max(len(raw_planes), cap))
            if item.get("z_idx") is not None
            else idx
        )
        raw_sub_bond = str(item.get("sub_stack_bonding") or "").strip().upper()
        sub_bond = raw_sub_bond if raw_sub_bond in VALID_SUB_STACK_BONDINGS else None
        raw_finish = str(item.get("paper_finish") or "").strip().lower()
        raw_finish = _finish_aliases.get(raw_finish, raw_finish)
        paper_fin = raw_finish if raw_finish in valid_finishes else None
        raw_thick = item.get("layer_thickness_mm")
        layer_thick = _parse_finite_float(raw_thick, -1.0, 0.15, 3.0) if raw_thick is not None else -1.0
        plane_row: Dict[str, Any] = {
            "z_idx": len(enforced),
            "_orig_z": orig_z_val,
            "role": str(item.get("role") or f"plane_{idx}").strip()[:64],
            "swatch_name": sw_name,
            "swatch_hex": sw_hex,
            "anchor_mode": raw_anchor,
            "allow_multipiece": bool(item.get("allow_multipiece", False)),
        }
        if item_ramp:
            plane_row["ramp_group"] = item_ramp
        tex_op = normalize_texture_op(item.get("texture_op"))
        if tex_op:
            plane_row["texture_op"] = tex_op
        dz_id = str(item.get("depth_zone_id") or "").strip()[:48]
        if dz_id:
            plane_row["depth_zone_id"] = dz_id
        if sub_bond:
            plane_row["sub_stack_bonding"] = sub_bond
        if layer_thick > 0.0:
            plane_row["layer_thickness_mm"] = round(float(layer_thick), 3)
        if paper_fin:
            plane_row["paper_finish"] = paper_fin
        enforced.append(plane_row)

    # If custom_palette is locked, ensure every user color (up to cap) is represented and alternate across depth layers.
    if palette_locked:
        for nm, hx in catalog:
            if len(enforced) >= cap:
                break
            if hx in used:
                continue
            enforced.append({
                "z_idx": len(enforced),
                "role": f"custom_plane_{len(enforced)}",
                "swatch_name": nm,
                "swatch_hex": hx,
                "anchor_mode": default_anchor,
                "allow_multipiece": False,
            })
            used.add(hx)
        # Alternate owned colors across foam-separated layers when cap > len(catalog) so 2-3 color palettes build depth!
        desired_locked_n = min(cap, max(len(catalog), min(5, cap)))
        while len(enforced) < desired_locked_n and len(catalog) >= 2:
            prev_hx = enforced[-1]["swatch_hex"]
            cands_alt = [
                (nm, hx) for nm, hx in catalog
                if hx != prev_hx and delta_e_hex(prev_hx, hx) >= MIN_ADJACENT_DE
            ] or [(nm, hx) for nm, hx in catalog if hx != prev_hx]
            if not cands_alt:
                break
            nm_a, hx_a = cands_alt[len(enforced) % len(cands_alt)]
            enforced.append({
                "z_idx": len(enforced),
                "role": f"foreground_accent_{len(enforced)}",
                "swatch_name": nm_a,
                "swatch_hex": hx_a,
                "anchor_mode": default_anchor,
                "allow_multipiece": False,
            })
        if len({p["swatch_hex"] for p in enforced}) == len(enforced):
            min_reorder_de = float(RAMP_INTRA_MIN_DE) if eff_style == "contour_relief" else float(MIN_ADJACENT_DE)
            enforced = _reorder_for_adjacent_de(enforced, min_reorder_de)
            pruned: List[Dict[str, Any]] = []
            for p in enforced:
                p_ramp = p.get("ramp_group")
                prev_r = pruned[-1].get("ramp_group") if pruned else None
                adj_req = (
                    float(RAMP_INTRA_MIN_DE)
                    if (eff_style == "contour_relief" and p_ramp and prev_r and p_ramp == prev_r)
                    else float(MIN_ADJACENT_DE)
                )
                if not pruned or delta_e_hex(pruned[-1]["swatch_hex"], p["swatch_hex"]) >= adj_req:
                    pruned.append(p)
            if len(pruned) >= 2:
                enforced = pruned
        else:
            # Ensure strictly contrasting adjacent swatches without collapsing distinct repeated layers
            for ai in range(1, len(enforced)):
                if enforced[ai]["swatch_hex"] == enforced[ai - 1]["swatch_hex"]:
                    alt = next(
                        ((nm, hx) for nm, hx in catalog if hx != enforced[ai - 1]["swatch_hex"]),
                        None,
                    )
                    if alt is not None:
                        enforced[ai]["swatch_name"], enforced[ai]["swatch_hex"] = alt
    else:
        min_desired = min(cap, max(2, min(4, len(catalog))))
        while len(enforced) < min_desired:
            prev_hex = enforced[-1]["swatch_hex"] if enforced else None
            # Pick maximally contrasting unused swatch
            best_cand = None
            best_score = -1.0
            for nm, hx in catalog:
                if hx in used:
                    continue
                if prev_hex is not None:
                    d_prev = delta_e_hex(prev_hex, hx)
                    if d_prev < MIN_ADJACENT_DE:
                        continue
                min_all = min((delta_e_hex(u, hx) for u in used), default=100.0)
                if min_all > best_score:
                    best_score = min_all
                    best_cand = (nm, hx)
            if best_cand is None:
                break
            used.add(best_cand[1])
            enforced.append({
                "z_idx": len(enforced),
                "role": "base_backing" if not enforced else f"story_plane_{len(enforced)}",
                "swatch_name": best_cand[0],
                "swatch_hex": best_cand[1],
                "anchor_mode": "base_full" if not enforced else default_anchor,
                "allow_multipiece": False,
            })

    # Enforce non-diecut backed_window glowing planes stay at z <= 1 (never z >= 2, which causes glowing bridges
    # across foreground snow/landforms).
    if not is_diecut and len(enforced) >= 3:
        misplaced_idx = [
            i for i, p in enumerate(enforced)
            if i >= 2 and p.get("anchor_mode") == "backed_window"
        ]
        if misplaced_idx:
            z0 = enforced[0]
            z0_l = float(_hex_to_lab(z0["swatch_hex"])[0])
            z0_role = str(z0.get("role", "")).lower()
            z0_is_luminous = (
                z0.get("anchor_mode") in ("base_full", "backed_window")
                and (
                    z0_l >= 62.0
                    or (
                        z0_l >= 48.0
                        and any(
                            tok in z0_role
                            for tok in (
                                "glow", "luminous", "backlight", "window", "lantern",
                                "sun", "moon", "light", "lamp", "candle", "fire",
                            )
                        )
                    )
                )
            )
            z1_is_bw = enforced[1].get("anchor_mode") == "backed_window"
            if not z0_is_luminous:
                if z1_is_bw:
                    move_i = misplaced_idx[0]
                    for ei in misplaced_idx[1:]:
                        enforced[ei]["anchor_mode"] = default_anchor
                        enforced[ei]["allow_multipiece"] = False
                    bw0 = enforced[1]
                    bw1 = enforced[move_i]
                    bw0["anchor_mode"] = "base_full"
                    bw0["allow_multipiece"] = False
                    bw1["anchor_mode"] = "backed_window"
                    bw1["allow_multipiece"] = False
                    if z0.get("anchor_mode") == "base_full":
                        z0["anchor_mode"] = default_anchor
                    rest = [p for i, p in enumerate(enforced) if i not in (1, move_i)]
                    enforced = [bw0, bw1] + rest
                else:
                    to_move = misplaced_idx[:2]
                    for ei in misplaced_idx[2:]:
                        enforced[ei]["anchor_mode"] = default_anchor
                        enforced[ei]["allow_multipiece"] = False
                    moved = [enforced[i] for i in to_move]
                    for mp in moved:
                        mp["allow_multipiece"] = False
                    moved[0]["anchor_mode"] = "base_full"
                    if len(moved) > 1:
                        moved[1]["anchor_mode"] = "backed_window"
                    if z0.get("anchor_mode") == "base_full":
                        z0["anchor_mode"] = default_anchor
                    move_set = set(to_move)
                    rest = [p for i, p in enumerate(enforced) if i not in move_set]
                    enforced = moved + rest
            else:
                if not z1_is_bw:
                    move_i = misplaced_idx[0]
                    for ei in misplaced_idx[1:]:
                        enforced[ei]["anchor_mode"] = default_anchor
                        enforced[ei]["allow_multipiece"] = False
                    bw1 = enforced[move_i]
                    bw1["anchor_mode"] = "backed_window"
                    bw1["allow_multipiece"] = False
                    rest = [p for i, p in enumerate(enforced) if i != move_i]
                    enforced = [rest[0], bw1] + rest[1:]
                else:
                    for ei in misplaced_idx:
                        enforced[ei]["anchor_mode"] = default_anchor
                        enforced[ei]["allow_multipiece"] = False

    # Enforce warm luminous multi-flame / candle / hearth / glowing-window planes onto full-bleed z=0 (L00)
    # so every candle flame, hearth fire, glowing window, and star shines through negative cutouts in upper sheets
    # with 1 piece per layer instead of losing small flames on z=1 behind a dark navy z=0!
    enforced, glow_z0_guards = _promote_luminous_glow_to_z0(
        enforced, is_diecut=is_diecut, default_anchor=default_anchor
    )

    raw_object_assemblies = normalize_object_assemblies(raw_plan.get("object_assemblies"))
    asm_orig_zs: set[int] = set()
    for _asm in raw_object_assemblies:
        if _asm.get("base_z_idx") is not None:
            asm_orig_zs.add(int(_asm["base_z_idx"]))
        for _pt in _asm.get("parts") or ():
            if _pt.get("z_idx") is not None:
                asm_orig_zs.add(int(_pt["z_idx"]))
    enforced_orig_zs = {int(p["_orig_z"]) for p in enforced if "_orig_z" in p}
    asm_covers_planes = len(asm_orig_zs & enforced_orig_zs) >= 2
    asm_dag_edges = _extract_assembly_dag_edges(raw_object_assemblies) if raw_object_assemblies else []

    # On framed night-sky cardinal cards, keep Emerald/Sage foliage BEFORE Espresso branch -> Crimson cardinal ->
    # Pure White snow/eye -> Honey Gold baubles/beak so base pine foliage never sits at z=6 causing depth inversion.
    # Bypass hardcoded character rank overrides whenever object_assemblies covers those planes.
    is_cardinal_card = bool(
        (not asm_covers_planes)
        and (not is_diecut)
        and allow_multipiece_applique
        and len(enforced) >= 5
        and any("cardinal" in str(p.get("role") or "").lower() or "cardinal" in str(p.get("description") or "").lower() for p in enforced)
    )
    skip_depth_order_resort = False
    if is_cardinal_card:
        def _cardinal_rank(p_item: Dict[str, Any]) -> Tuple[int, int]:
            r_l = str(p_item.get("role") or "").lower()
            sw_l = str(p_item.get("swatch_name") or "").lower()
            if "emerald" in sw_l:
                return (1, int(p_item.get("z_idx", 1)))
            if "sage" in sw_l:
                return (2, int(p_item.get("z_idx", 2)))
            if "espresso" in sw_l or "bark" in sw_l:
                return (3, int(p_item.get("z_idx", 3)))
            if "crimson" in sw_l or "red" in sw_l:
                return (4, int(p_item.get("z_idx", 4)))
            if "white" in sw_l or "ivory" in sw_l:
                return (5, int(p_item.get("z_idx", 5)))
            if "gold" in sw_l or "honey" in sw_l:
                return (6, int(p_item.get("z_idx", 6)))
            if "pine" in r_l:
                return (1, int(p_item.get("z_idx", 1)))
            if "holly" in r_l or "foliage" in r_l:
                return (2, int(p_item.get("z_idx", 2)))
            return (4, int(p_item.get("z_idx", 4)))
        c_tail = sorted(enforced[1:], key=_cardinal_rank)
        for cp in c_tail:
            cp["anchor_mode"] = "multipiece_applique"
            cp["allow_multipiece"] = True
        enforced = [enforced[0]] + c_tail
        glow_z0_guards.append("enforced_cardinal_card_layer_order")
        skip_depth_order_resort = True

    # On framed Nutcracker + tree cards, keep Emerald tree at z=1 (FOAM_TAPE cohesive tree) -> Coral Peach face/hands ->
    # Crimson coat/poinsettias/baubles -> Warm Ivory beard/pants/gifts -> Espresso hat/belt/boots/trunk -> Honey Gold trim.
    # Bypass hardcoded character rank inversions whenever object_assemblies covers those planes.
    is_nutcracker_card = bool(
        (not asm_covers_planes)
        and (not is_diecut)
        and allow_multipiece_applique
        and len(enforced) >= 5
        and any("nutcracker" in str(p.get("role") or "").lower() or "nutcracker" in str(p.get("description") or "").lower() for p in enforced)
    )
    if is_nutcracker_card:
        def _nutcracker_rank(p_item: Dict[str, Any]) -> Tuple[int, int]:
            r_l = str(p_item.get("role") or "").lower()
            sw_l = str(p_item.get("swatch_name") or "").lower()
            if "emerald" in sw_l or "forest" in sw_l or "pine" in sw_l:
                return (1, int(p_item.get("z_idx", 1)))
            if "crimson" in sw_l or "red" in sw_l:
                return (2, int(p_item.get("z_idx", 2)))
            if "peach" in sw_l or "coral" in sw_l:
                return (3, int(p_item.get("z_idx", 3)))
            if "ivory" in sw_l or "white" in sw_l:
                return (4, int(p_item.get("z_idx", 4)))
            if "espresso" in sw_l or "bark" in sw_l:
                return (5, int(p_item.get("z_idx", 5)))
            if "gold" in sw_l or "honey" in sw_l:
                return (6, int(p_item.get("z_idx", 6)))
            if "christmas_tree" in r_l:
                return (1, int(p_item.get("z_idx", 1)))
            return (4, int(p_item.get("z_idx", 4)))
        n_tail = sorted(enforced[1:], key=_nutcracker_rank)
        n_tail[0]["anchor_mode"] = "centered_foam_hero"
        n_tail[0]["allow_multipiece"] = False
        for np_i in n_tail[1:]:
            np_i["anchor_mode"] = "multipiece_applique"
            np_i["allow_multipiece"] = True
        enforced = [enforced[0]] + n_tail
        glow_z0_guards.append("enforced_nutcracker_card_layer_order")
        skip_depth_order_resort = True

    # On framed fireplace/stocking scenes, mantel+firebox_arch+crossed_logs form disconnected dark structural pieces;
    # promote to multipiece_applique so realizer never drops logs/arch legs via single-CC _keep_largest_cc.
    if (not is_diecut) and allow_multipiece_applique:
        for p_fp in enforced[2:]:
            r_fp = str(p_fp.get("role") or "").lower()
            if any(tok in r_fp for tok in ("crossed_logs", "firebox_arch", "hearth_logs")) and not p_fp.get("allow_multipiece", False):
                p_fp["anchor_mode"] = "multipiece_applique"
                p_fp["allow_multipiece"] = True
                glow_z0_guards.append("promoted_fireplace_arch_logs_multipiece")

    # On framed hanging-bauble / ornament cards, ensure strict back-to-front ordering:
    # Deep Pine backdrop -> Crimson baubles/ribbons -> Honey Gold medallions/snowflakes -> Warm Ivory medallions -> Sage Leaf top foliage.
    if (
        (not asm_covers_planes)
        and (not is_diecut)
        and (not is_cardinal_card)
        and (not is_nutcracker_card)
        and allow_multipiece_applique
        and len(enforced) >= 4
        and any("bauble" in str(p.get("role") or "").lower() or "ornament" in str(p.get("role") or "").lower() for p in enforced)
    ):
        fol_re = re.compile(r"(?:^|[_\W])(pine|holly|bough|boughs|foliage|canopy|greenery|sage|leaf|leaves)(?:$|[_\W])", re.IGNORECASE)
        p0_role_l = str(enforced[0].get("role") or "").lower()
        p0_sw_l = str(enforced[0].get("swatch_name") or "").lower()
        if "pine" in p0_role_l or "pine" in p0_sw_l or "forest" in p0_sw_l:
            def _bauble_card_rank(p_item: Dict[str, Any]) -> Tuple[int, int]:
                r_l = str(p_item.get("role") or "").lower()
                sw_l = str(p_item.get("swatch_name") or "").lower()
                if fol_re.search(r_l) or "sage" in sw_l:
                    return (4, int(p_item.get("z_idx", 9)))
                if ("crimson" in sw_l or "red" in sw_l) and ("bauble" in r_l or "ornament" in r_l or "ribbon" in r_l or "bow" in r_l):
                    return (1, int(p_item.get("z_idx", 1)))
                if "gold" in sw_l or "honey" in sw_l or "marigold" in sw_l:
                    return (2, int(p_item.get("z_idx", 2)))
                if "ivory" in sw_l or "cream" in sw_l or "white" in sw_l:
                    return (3, int(p_item.get("z_idx", 3)))
                return (2, int(p_item.get("z_idx", 2)))
            tail_sorted = sorted(enforced[1:], key=_bauble_card_rank)
            for tp in tail_sorted:
                tp["anchor_mode"] = "multipiece_applique"
                tp["allow_multipiece"] = True
                if fol_re.search(str(tp.get("role") or "")) or "sage" in str(tp.get("swatch_name") or "").lower():
                    tp["role"] = "top_serrated_holly_leaf_clusters"
            enforced = [enforced[0]] + tail_sorted
            glow_z0_guards.append("enforced_bauble_card_layer_order")
            skip_depth_order_resort = True
        else:
            p1_role = str(enforced[1].get("role") or "")
            p1_sw = str(enforced[1].get("swatch_name") or "")
            if (fol_re.search(p1_role) or "sage" in p1_sw.lower()) and not ("sky" in p1_role.lower() or "backdrop" in p1_role.lower()):
                fol_plane = enforced.pop(1)
                fol_plane["anchor_mode"] = "multipiece_applique"
                fol_plane["allow_multipiece"] = True
                enforced.append(fol_plane)
                glow_z0_guards.append("moved_bauble_canopy_foliage_to_foreground")

    # Enforce explicit object_assemblies topological DAG order (base_z_idx -> parent_z_idx -> child) when present.
    dag_reordered = False
    if asm_covers_planes and asm_dag_edges:
        enforced, dag_reordered, dag_guards = _enforce_assembly_dag_order(enforced, raw_object_assemblies)
        glow_z0_guards.extend(dag_guards)

    # Re-index and enforce anchor_mode / topology contract strictly.
    for z, p in enumerate(enforced):
        p["z_idx"] = z
        if z == 0:
            p["anchor_mode"] = "base_full"
            p["allow_multipiece"] = False
        elif not allow_multipiece_applique:
            if p["anchor_mode"] in ("multipiece_applique", "base_full"):
                p["anchor_mode"] = default_anchor
            elif is_diecut and p["anchor_mode"] == "frame_anchored":
                p["anchor_mode"] = "centered_foam_hero"
            p["allow_multipiece"] = False
        else:
            if p["anchor_mode"] == "base_full":
                p["anchor_mode"] = default_anchor
                p["allow_multipiece"] = False
            elif p["allow_multipiece"] or p["anchor_mode"] == "multipiece_applique":
                p["anchor_mode"] = "multipiece_applique"
                p["allow_multipiece"] = True
            elif is_diecut and p["anchor_mode"] == "frame_anchored":
                p["anchor_mode"] = "centered_foam_hero"

    # Enforce strict back-to-front depth progression (midground walls/hedges/clouds behind foreground hero towers).
    if skip_depth_order_resort:
        depth_reordered = False
        depth_order_guards: List[str] = []
    else:
        enforced, depth_reordered, depth_order_guards = _enforce_back_to_front_depth_order(
            enforced,
            is_diecut=is_diecut,
            style_profile=eff_style,
            protected_dag_edges=asm_dag_edges or None,
        )
    if depth_reordered or dag_reordered:
        for z, p in enumerate(enforced):
            p["z_idx"] = z
            if z == 0:
                p["anchor_mode"] = "base_full"
                p["allow_multipiece"] = False

    orig_to_new_z: Dict[int, int] = {}
    for z, p in enumerate(enforced):
        if "_orig_z" in p:
            orig_to_new_z.setdefault(int(p.pop("_orig_z")), z)
    planes_reordered = depth_reordered or dag_reordered or any(orig_z != new_z for orig_z, new_z in orig_to_new_z.items())
    enforced_assemblies = _remap_object_assemblies(raw_object_assemblies, orig_to_new_z, len(enforced))

    # Normalize optional planned focal_heroes (with bbox_1000) before multi-hero & centered-hero topology checks.
    enforced_heroes: List[Dict[str, Any]] = []
    raw_heroes_in = raw_plan.get("focal_heroes")
    if isinstance(raw_heroes_in, list):
        for h_idx, h_item in enumerate(raw_heroes_in[:12]):
            if not isinstance(h_item, dict):
                continue
            bb = _normalize_bbox_1000(h_item.get("bbox_1000"))
            h_name = str(h_item.get("name") or h_item.get("role") or f"hero_{h_idx}").strip()[:80]
            h_rec: Dict[str, Any] = {"name": h_name}
            if h_item.get("target_z_idx") is not None:
                raw_tz = _parse_plane_idx(h_item.get("target_z_idx"), max(len(enforced), len(raw_planes)))
                if planes_reordered and raw_tz in orig_to_new_z:
                    h_rec["target_z_idx"] = orig_to_new_z[raw_tz]
                else:
                    h_rec["target_z_idx"] = _parse_plane_idx(h_item.get("target_z_idx"), len(enforced))
            if bb is not None:
                h_rec["bbox_1000"] = bb
            if h_item.get("role"):
                h_rec["role"] = str(h_item["role"]).strip()[:64]
            if h_item.get("is_backdrop"):
                h_rec["is_backdrop"] = True
            enforced_heroes.append(h_rec)

    # Guard against LLM [xmin, ymin, xmax, ymax] vs [ymin, xmin, ymax, xmax] axis swap in focal_heroes:
    # if named "left" and "right" heroes separate strongly along coord[0,2] (y-slot) while overlapping in coord[1,3] (x-slot),
    # transpose [a, b, c, d] -> [b, a, d, c] so every downstream bbox check aligns with true (y, x) canvas geometry!
    if len(enforced_heroes) >= 2:
        left_bbs = [
            h["bbox_1000"] for h in enforced_heroes
            if h.get("bbox_1000") and "left" in str(h.get("name", "")).lower() and "right" not in str(h.get("name", "")).lower()
        ]
        right_bbs = [
            h["bbox_1000"] for h in enforced_heroes
            if h.get("bbox_1000") and "right" in str(h.get("name", "")).lower() and "left" not in str(h.get("name", "")).lower()
        ]
        if left_bbs and right_bbs:
            ly_c = float(np.mean([0.5 * (b[0] + b[2]) for b in left_bbs]))
            ry_c = float(np.mean([0.5 * (b[0] + b[2]) for b in right_bbs]))
            lx_c = float(np.mean([0.5 * (b[1] + b[3]) for b in left_bbs]))
            rx_c = float(np.mean([0.5 * (b[1] + b[3]) for b in right_bbs]))
            if (ry_c - ly_c) >= 250.0 and abs(rx_c - lx_c) <= 120.0:
                for h_rec in enforced_heroes:
                    bb = h_rec.get("bbox_1000")
                    if bb and len(bb) == 4:
                        h_rec["bbox_1000"] = [bb[1], bb[0], bb[3], bb[2]]

    # Hero-vs-Backdrop Swatch Contrast Reservation (when palette is not locked):
    # Guarantee CIE Lab dE >= 26.0 between every non-celestial hero plane and backdrop/sky/water planes,
    # and dE >= 20.0 pairwise among foreground hero swatches so declared heroes never blend into the backdrop!
    hero_contrast_guards: List[str] = []
    if (not palette_locked) and len(enforced) >= 3:
        _bg_contrast_toks = frozenset({
            "sky", "night", "twilight", "dusk", "dawn", "water", "ocean", "sea",
            "pond", "lake", "backdrop", "background", "atmosphere", "horizon", "void",
        })
        _celestial_contrast_toks = frozenset({
            "moon", "sun", "star", "stars", "starlight", "aurora", "cloud", "clouds",
            "sky", "glow", "halo", "sunburst", "sunbeam", "galaxy", "constellation",
        })
        backdrop_idxs: List[int] = []
        z0_role_toks = set(_ROLE_TOKEN_RE.findall(str(enforced[0].get("role") or "").lower()))
        z0_is_lum_glow = (
            _is_warm_luminous_swatch(enforced[0]["swatch_hex"])
            or bool(z0_role_toks & {"glow", "luminous", "starlight", "window", "flame", "candle", "backlight"})
        )
        if not z0_is_lum_glow:
            backdrop_idxs.append(0)
        if len(enforced) >= 2:
            z1_role_toks = set(_ROLE_TOKEN_RE.findall(str(enforced[1].get("role") or "").lower()))
            z1_am = str(enforced[1].get("anchor_mode") or "").strip().lower()
            if (z1_role_toks & _bg_contrast_toks) or (z0_is_lum_glow and z1_am in ("frame_anchored", "base_full")):
                backdrop_idxs.append(1)
        if not backdrop_idxs:
            backdrop_idxs.append(0)

        hero_plane_idxs: List[int] = []
        seen_hp: set[int] = set()
        for h_rec in enforced_heroes:
            if h_rec.get("is_backdrop"):
                continue
            bb = h_rec.get("bbox_1000")
            if bb is not None and _is_backdrop_hero_entry(h_rec, bb):
                continue
            h_toks = set(_ROLE_TOKEN_RE.findall(f"{h_rec.get('name', '')} {h_rec.get('role', '')}".lower()))
            if h_toks and (h_toks & _celestial_contrast_toks) and not (h_toks - _celestial_contrast_toks - {"the", "a", "in", "of", "and"}):
                continue
            tz = h_rec.get("target_z_idx")
            if isinstance(tz, int) and 1 <= tz < len(enforced) and tz not in backdrop_idxs and tz not in seen_hp:
                p_toks = set(_ROLE_TOKEN_RE.findall(str(enforced[tz].get("role") or "").lower()))
                if not (p_toks & _celestial_contrast_toks and not (p_toks - _celestial_contrast_toks)):
                    seen_hp.add(tz)
                    hero_plane_idxs.append(tz)
        for zi, p in enumerate(enforced):
            if zi in backdrop_idxs or zi in seen_hp or zi < 2:
                continue
            if str(p.get("anchor_mode") or "").strip().lower() == "centered_foam_hero":
                p_toks = set(_ROLE_TOKEN_RE.findall(str(p.get("role") or "").lower()))
                if not (p_toks & _celestial_contrast_toks):
                    seen_hp.add(zi)
                    hero_plane_idxs.append(zi)
        hero_plane_idxs.sort()

        if hero_plane_idxs and backdrop_idxs:
            bg_hexes = [enforced[bi]["swatch_hex"] for bi in backdrop_idxs]
            for h_idx, z_h in enumerate(hero_plane_idxs):
                cur_hex = enforced[z_h]["swatch_hex"]
                min_bg_de = min(delta_e_hex(cur_hex, bh) for bh in bg_hexes)
                prior_hero_hexes = [enforced[z_o]["swatch_hex"] for z_o in hero_plane_idxs[:h_idx]]
                min_fg_de = min((delta_e_hex(cur_hex, fh) for fh in prior_hero_hexes), default=999.0)
                if min_bg_de >= 26.0 and min_fg_de >= 20.0:
                    continue
                cur_lab = _hex_to_lab(cur_hex)
                used_other = {enforced[k]["swatch_hex"] for k in range(len(enforced)) if k != z_h}
                other_hero_hexes = [enforced[z_o]["swatch_hex"] for z_o in hero_plane_idxs if z_o != z_h]
                adj_hexes = [
                    enforced[k]["swatch_hex"]
                    for k in (z_h - 1, z_h + 1)
                    if 0 <= k < len(enforced)
                ]
                dists_cat = np.linalg.norm(cat_labs - cur_lab[None, :], axis=1)
                order_cat = np.argsort(dists_cat)
                best_swap: Optional[Tuple[str, str]] = None
                for min_other_all in (MIN_PAIRWISE_DE, 15.0, MIN_ADJACENT_DE, 0.0):
                    for ci in order_cat:
                        cand_nm, cand_hx = catalog[int(ci)]
                        if cand_hx in used_other:
                            continue
                        if any(delta_e_hex(cand_hx, bh) < 26.0 for bh in bg_hexes):
                            continue
                        if any(delta_e_hex(cand_hx, fh) < 20.0 for fh in other_hero_hexes):
                            continue
                        if any(delta_e_hex(cand_hx, ah) < MIN_ADJACENT_DE for ah in adj_hexes):
                            continue
                        if min_other_all > 0.0 and any(delta_e_hex(cand_hx, uh) < min_other_all for uh in used_other):
                            continue
                        best_swap = (cand_nm, cand_hx)
                        break
                    if best_swap is not None:
                        break
                if best_swap is not None:
                    old_nm, old_hx = enforced[z_h]["swatch_name"], cur_hex
                    enforced[z_h]["swatch_name"], enforced[z_h]["swatch_hex"] = best_swap
                    hero_contrast_guards.append(
                        f"Hero-vs-backdrop contrast reservation: swapped z={z_h} ({enforced[z_h]['role']}) "
                        f"from {old_nm} ({old_hx}) to {best_swap[0]} ({best_swap[1]}) to guarantee "
                        "CIE Lab dE >= 26.0 against backdrop and >= 20.0 across hero swatches."
                    )

        # Structural surround vs foreground hero contrast guard (e.g. fireplace stone/bricks behind red stockings/bow):
        # ensure brick/hearth/stone surround planes maintain CIE Lab dE >= 28.0 against hero planes above them
        # so Crimson stockings/bows never trigger Gate 11 Check B (< 24.0 dE)!
        _surround_toks = frozenset({"brick", "bricks", "fireplace", "hearth", "stone", "surround", "pilaster"})
        _surround_excl = frozenset({"mantel", "beam", "shelf", "log", "logs", "flame", "fire", "stocking", "bow"})
        for z_s in range(1, len(enforced)):
            s_toks = set(_ROLE_TOKEN_RE.findall(str(enforced[z_s].get("role") or "").lower()))
            if not (s_toks & _surround_toks) or (s_toks & _surround_excl):
                continue
            s_hex = enforced[z_s]["swatch_hex"]
            upper_hexes = [enforced[z_u]["swatch_hex"] for z_u in range(z_s + 1, len(enforced))]
            if not upper_hexes or min(delta_e_hex(s_hex, uh) for uh in upper_hexes) >= 28.0:
                continue
            used_other_s = {enforced[k]["swatch_hex"] for k in range(len(enforced)) if k != z_s}
            for pref_nm, pref_hx in (("Pewter Mist", "#929BA3"), ("Dove Grey", "#AEB5BC"), ("Slate Pewter", "#6F7882")):
                if pref_hx not in used_other_s and all(delta_e_hex(pref_hx, uh) >= 28.0 for uh in upper_hexes):
                    old_snm, old_shx = enforced[z_s]["swatch_name"], s_hex
                    enforced[z_s]["swatch_name"] = pref_nm
                    enforced[z_s]["swatch_hex"] = pref_hx
                    hero_contrast_guards.append(
                        f"Surround contrast guard: swapped z={z_s} ({enforced[z_s]['role']}) "
                        f"from {old_snm} ({old_shx}) to {pref_nm} ({pref_hx}) for >= 28 dE against foreground heroes."
                    )
                    break

    # Auto-promote any plane hosting >=2 distinct floating heroes (or explicit plural floating heroes) to
    # multipiece_applique when allow_multipiece_applique=True so single-CC pruning never deletes a 2nd balloon/koi.
    multi_hero_guards = _enforce_multi_hero_multipiece(
        enforced, enforced_heroes, allow_multipiece_applique=allow_multipiece_applique
    )

    # Auto-prefer centered_foam_hero for up to 2 standalone central focal-hero planes (z >= 3) on framed shadowboxes
    # so cabins/boats/birds sitting inside snow/water/sky never drag tapering tethers down to the outer frame edge.
    if eff_mode in ("shadowbox_framed", "photo_shadowbox"):
        centered_count = sum(1 for p in enforced if p.get("anchor_mode") == "centered_foam_hero")
        for p in reversed(enforced):
            if centered_count >= 2:
                break
            if int(p.get("z_idx", 0)) < 3:
                continue
            if p.get("anchor_mode") in ("base_full", "backed_window", "multipiece_applique", "centered_foam_hero"):
                continue
            if p.get("allow_multipiece", False):
                continue
            if allow_multipiece_applique and _is_plural_floating_hero_role(str(p.get("role", ""))):
                continue
            if _is_standalone_central_hero_role(str(p.get("role", ""))):
                p["anchor_mode"] = "centered_foam_hero"
                p["allow_multipiece"] = False
                centered_count += 1

    # Normalize pen accents into clean structured records (empty unless opt-in Joy Pen accents are enabled)
    raw_pens = raw_plan.get("pen_accents") if isinstance(raw_plan.get("pen_accents"), list) else []
    pen_accents: List[Dict[str, Any]] = []
    if enable_pen_accents:
        n_planes = len(enforced)
        for item in raw_pens:
            if isinstance(item, str) and item.strip():
                pen_accents.append({
                    "target": item.strip()[:80],
                    "color_hex": "#17191C",
                    "stroke_mm": 0.4,
                    "plane_z_idx": max(0, n_planes - 1),
                })
            elif isinstance(item, dict) and str(item.get("target") or "").strip():
                raw_pz = _parse_plane_idx(item.get("plane_z_idx"), max(n_planes, len(raw_planes)))
                pz_int = (
                    orig_to_new_z[raw_pz]
                    if (planes_reordered and raw_pz in orig_to_new_z)
                    else _parse_plane_idx(item.get("plane_z_idx"), n_planes)
                )
                stroke = _parse_finite_float(item.get("stroke_mm"), 0.4, 0.25, 1.0)
                pen_accents.append({
                    "target": str(item["target"]).strip()[:80],
                    "color_hex": _normalize_hex(str(item.get("color_hex") or "#17191C")) or "#17191C",
                    "stroke_mm": round(stroke, 2),
                    "plane_z_idx": pz_int,
                })

    raw_frame = raw_plan.get("frame_recommendation")
    locked_frame = _resolve_active_frame_shape(eff_mode, frame_shape)
    default_frame = "none" if is_diecut else "arch"
    if isinstance(raw_frame, dict):
        raw_shape = str(raw_frame.get("shape") or "").strip().lower()
        if raw_shape not in (*_ACTIVE_FRAME_SHAPES, "none"):
            raw_shape = default_frame
        frame_rec: Dict[str, Any] = {
            "shape": raw_shape,
            "style": str(raw_frame.get("style", "clean")),
            "rationale": str(raw_frame.get("rationale", "Balances depth separation and rabbet support.")),
        }
    elif isinstance(raw_frame, str) and raw_frame.strip():
        frame_rec = {
            "shape": default_frame,
            "style": "clean",
            "rationale": raw_frame.strip(),
        }
    else:
        frame_rec = {
            "shape": default_frame,
            "style": "clean",
            "rationale": "Matches craft mode while anchoring perimeter silhouettes.",
        }

    eff_border_mm = round(max(0.0, float(frame_border_mm or 0.0)), 1)
    if locked_frame is not None:
        if frame_rec["shape"] != locked_frame:
            frame_rec["shape"] = locked_frame
            if locked_frame in _ACTIVE_FRAME_SHAPES:
                frame_rec["rationale"] = (
                    f"Locked to active {locked_frame} mat aperture"
                    + (f" ({eff_border_mm:.1f} mm border)" if eff_border_mm > 0.0 else "")
                    + "; compose all focal subjects safely inside the aperture opening."
                )
            else:
                frame_rec["rationale"] = "Matches active frameless/die-cut craft mode."
    if frame_rec["shape"] in _ACTIVE_FRAME_SHAPES and eff_border_mm > 0.0:
        frame_rec["border_mm"] = eff_border_mm

    band_guards = _sanitize_overloaded_bg_fg_planes(enforced, is_diecut, active_frame_shape=frame_rec["shape"])

    raw_focal_in = raw_plan.get("focal_subjects")
    focal: List[str] = []
    if isinstance(raw_focal_in, list):
        for f_idx, f_item in enumerate(raw_focal_in[:8]):
            if isinstance(f_item, dict):
                fn = str(f_item.get("name") or f_item.get("subject") or "").strip()
                if fn:
                    focal.append(fn)
                if not enforced_heroes and f_item.get("bbox_1000") is not None:
                    bb = _normalize_bbox_1000(f_item.get("bbox_1000"))
                    if bb is not None:
                        enforced_heroes.append({"name": fn or f"hero_{f_idx}", "bbox_1000": bb})
            elif f_item is not None and str(f_item).strip():
                focal.append(str(f_item).strip())
    else:
        focal = _coerce_str_list(raw_focal_in, 8)

    moves = _coerce_str_list(raw_plan.get("composition_moves"), 10)
    for guard in (*glow_z0_guards, *depth_order_guards, *hero_contrast_guards, *multi_hero_guards, *band_guards):
        if not any(guard.lower() in m.lower() for m in moves):
            moves.append(guard)

    aperture_clipping_warning = ""
    aperture_clipping_guard: Dict[str, Any] = {}
    if frame_rec["shape"] in ("arch", "oval", "scalloped"):
        eff_w = float(w_mm) if (w_mm is not None and float(w_mm) > 0.0) else (152.4 if frame_rec["shape"] == "oval" else 127.0)
        eff_h = float(h_mm) if (h_mm is not None and float(h_mm) > 0.0) else (152.4 if frame_rec["shape"] == "oval" else 177.8)
        probe_plan: Dict[str, Any] = {"focal_heroes": enforced_heroes, "z_planes": enforced}
        if isinstance(raw_plan.get("peeler_meta"), dict):
            probe_plan["peeler_meta"] = raw_plan["peeler_meta"]
        clip_report = _check_aperture_hero_clipping(
            probe_plan,
            frame_rec["shape"],
            eff_border_mm,
            eff_w,
            eff_h,
        )
        if clip_report["any_clipped"]:
            aperture_clipping_guard = clip_report
            aperture_clipping_warning = clip_report["warning"]
            if clip_report.get("source") == "focal_heroes":
                for row in clip_report["clipped_heroes"]:
                    ridx = int(row["index"])
                    if 0 <= ridx < len(enforced_heroes):
                        enforced_heroes[ridx]["original_bbox_1000"] = list(row["bbox_1000"])
                        enforced_heroes[ridx]["bbox_1000"] = list(row["clamped_bbox_1000"])
                        enforced_heroes[ridx]["aperture_nudged"] = True
            if aperture_clipping_warning and not any(aperture_clipping_warning.lower() in m.lower() for m in moves):
                moves.append(aperture_clipping_warning)

    notes_clean = (iterative_notes or "").strip()
    if notes_clean and not any(notes_clean.lower() in m.lower() for m in moves):
        moves.append(f"Director note applied: {notes_clean}")

    has_custom_text = bool((custom_text or "").strip())
    eff_eyelet = (
        bool(include_hanging_eyelet)
        if include_hanging_eyelet is not None
        else (eff_mode == "diecut_ornament")
    )

    distinct_hexes = sorted({p["swatch_hex"] for p in enforced})
    pairwise_des = [
        delta_e_hex(distinct_hexes[i], distinct_hexes[j])
        for i in range(len(distinct_hexes))
        for j in range(i + 1, len(distinct_hexes))
    ]
    out_plan: Dict[str, Any] = {
        "mode": eff_mode,
        "style_profile": eff_style,
        "mood": str(raw_plan.get("mood") or "warm storybook depth").strip(),
        "story_essence": str(raw_plan.get("story_essence") or "Layered paper-cut scene built from distinct foreground, midground, and sky planes.").strip(),
        "focal_subjects": focal or ["primary hero silhouette"],
        "focal_heroes": enforced_heroes,
        "z_planes": enforced,
        "object_assemblies": enforced_assemblies,
        "palette_locked": bool(palette_locked),
        "composition_moves": moves or [
            "Simplify fine surface textures into bold cuttable matte planes.",
            "Reveal small bright highlights through backed-through window cutouts.",
        ],
        "pen_accents": pen_accents,
        "frame_recommendation": frame_rec,
        "active_frame_shape": frame_rec["shape"],
        "frame_border_mm": eff_border_mm if frame_rec["shape"] in _ACTIVE_FRAME_SHAPES else 0.0,
        "has_custom_text": has_custom_text,
        "include_hanging_eyelet": eff_eyelet,
        "adaptation_latitude": adaptation_latitude,
        "allow_multipiece_applique": bool(allow_multipiece_applique),
        "rationale": str(raw_plan.get("rationale") or _LATITUDE_BRIEFS[adaptation_latitude]).strip(),
        "director_notes": notes_clean or str(raw_plan.get("director_notes") or "").strip(),
        "min_pairwise_swatch_dE": round(min(pairwise_des), 2) if pairwise_des else 0.0,
        "engine_used": engine_used,
    }
    if aperture_clipping_warning:
        out_plan["aperture_clipping_warning"] = aperture_clipping_warning
    if aperture_clipping_guard:
        out_plan["aperture_clipping_guard"] = aperture_clipping_guard
    return out_plan


def _deterministic_kmeans_lab(pixels_lab: np.ndarray, k: int, iters: int = 12) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic farthest-point-seeded k-means clustering in CIE Lab."""
    n = len(pixels_lab)
    k = max(1, min(int(k), n))
    # Seed 0 = pixel closest to median Lab
    med = np.median(pixels_lab, axis=0)
    first = int(np.argmin(np.linalg.norm(pixels_lab - med[None, :], axis=1)))
    centers = [pixels_lab[first].copy()]
    min_d = np.linalg.norm(pixels_lab - centers[0][None, :], axis=1)
    for _ in range(1, k):
        nxt = int(np.argmax(min_d))
        centers.append(pixels_lab[nxt].copy())
        d_new = np.linalg.norm(pixels_lab - centers[-1][None, :], axis=1)
        min_d = np.minimum(min_d, d_new)
    c_arr = np.stack(centers, axis=0).astype(np.float32)
    labels = np.zeros(n, dtype=np.int32)
    for _ in range(iters):
        dists = np.linalg.norm(pixels_lab[:, None, :] - c_arr[None, :, :], axis=2)
        new_labels = np.argmin(dists, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for ci in range(k):
            pts = pixels_lab[labels == ci]
            if len(pts) > 0:
                c_arr[ci] = pts.mean(axis=0)
    return c_arr, labels


def _fallback_plan(
    img_rgb: Optional[np.ndarray],
    prompt: str,
    *,
    mode: str,
    w_mm: float,
    h_mm: float,
    max_layers: int,
    catalog: List[Tuple[str, str]],
    palette_locked: bool,
    adaptation_latitude: str,
    allow_multipiece_applique: bool,
    enable_pen_accents: bool = False,
    iterative_notes: str,
    frame_shape: Optional[str] = None,
    frame_border_mm: float = 0.0,
    custom_text: Optional[str] = None,
    include_hanging_eyelet: Optional[bool] = None,
    style_profile: str = "classic",
) -> Dict[str, Any]:
    """Deterministic offline AdaptationPlan builder for unit tests and keyless execution."""
    eff_style = str(style_profile or "classic").strip().lower()
    if eff_style not in VALID_STYLE_PROFILES:
        eff_style = "classic"
    target_n = max(2, int(max_layers)) if palette_locked else max(2, min(int(max_layers), len(catalog)))
    if not palette_locked and eff_style != "contour_relief":
        target_n = min(target_n, 8 if adaptation_latitude != "bold" else 6)

    chosen_planes: List[Dict[str, Any]] = []
    if img_rgb is not None and img_rgb.ndim == 3 and img_rgb.shape[2] >= 3 and not palette_locked:
        small = cv2.resize(_to_uint8_rgb(img_rgb), (128, 128), interpolation=cv2.INTER_AREA)
        lab_img = rgb_to_true_lab(small).astype(np.float32)
        ys = np.linspace(0.0, 1.0, 128, dtype=np.float32)[:, None]
        y_grid = np.broadcast_to(ys, (128, 128)).reshape(-1)
        flat_lab = lab_img.reshape(-1, 3)

        k_clust = min(max(target_n + 2, 6), 14)
        centers, labels = _deterministic_kmeans_lab(flat_lab, k_clust)
        cat_labs = np.stack([_hex_to_lab(hx) for _, hx in catalog], axis=0)

        # Rank clusters back-to-front: bright/upper sky first, dark/lower foreground last
        cluster_rows = []
        for ci in range(len(centers)):
            m = labels == ci
            cnt = int(m.sum())
            if cnt == 0:
                continue
            mean_y = float(y_grid[m].mean())
            l_val = float(centers[ci, 0])
            # Lower depth_score -> deeper (sky/bright glowing backing); higher -> foreground
            depth_score = 0.65 * mean_y + 0.35 * (1.0 - l_val / 100.0)
            cluster_rows.append((depth_score, -cnt, ci, centers[ci]))
        cluster_rows.sort()

        used_hexes: set[str] = set()
        for _, _, _, clab in cluster_rows:
            if len(chosen_planes) >= target_n:
                break
            dists = np.linalg.norm(cat_labs - clab[None, :], axis=1)
            prev_lab = _hex_to_lab(chosen_planes[-1]["swatch_hex"]) if chosen_planes else None
            for idx in np.argsort(dists):
                nm, hx = catalog[int(idx)]
                if hx in used_hexes:
                    continue
                if prev_lab is not None and float(np.linalg.norm(cat_labs[int(idx)] - prev_lab)) < MIN_ADJACENT_DE:
                    continue
                used_hexes.add(hx)
                z = len(chosen_planes)
                is_framed_mode = mode in ("shadowbox_framed", "photo_shadowbox", "led_lightbox")
                is_mp_slot = bool(
                    allow_multipiece_applique
                    and (
                        (z == target_n - 2 and target_n >= 4)
                        if is_framed_mode
                        else (z == target_n - 1)
                    )
                )
                chosen_planes.append({
                    "z_idx": z,
                    "role": "sky_and_glow_backing" if z == 0 else (
                        "foreground_hero" if z == target_n - 1 else f"depth_plane_{z}"
                    ),
                    "swatch_name": nm,
                    "swatch_hex": hx,
                    "anchor_mode": "base_full" if z == 0 else (
                        "multipiece_applique" if is_mp_slot else "frame_anchored"
                    ),
                    "allow_multipiece": is_mp_slot,
                })
                break
    else:
        # Order catalog swatches light-to-dark (classic paper-craft depth progression) and repeat/alternate if palette_locked
        ranked = sorted(
            catalog,
            key=lambda item: -float(_hex_to_lab(item[1])[0]),
        )
        eff_n = min(target_n, max(len(ranked), min(5, target_n))) if palette_locked else min(target_n, len(ranked))
        is_framed_mode = mode in ("shadowbox_framed", "photo_shadowbox", "led_lightbox")
        for z in range(eff_n):
            nm, hx = ranked[z % len(ranked)]
            if z > 0 and hx == chosen_planes[-1]["swatch_hex"] and len(ranked) >= 2:
                nm, hx = ranked[(z + 1) % len(ranked)]
            is_mp_slot = bool(
                allow_multipiece_applique
                and (
                    (z == eff_n - 2 and eff_n >= 4)
                    if is_framed_mode
                    else (z == eff_n - 1)
                )
            )
            chosen_planes.append({
                "z_idx": z,
                "role": "base_backing" if z == 0 else (
                    "foreground_accent" if z == eff_n - 1 else f"mid_plane_{z}"
                ),
                "swatch_name": nm,
                "swatch_hex": hx,
                "anchor_mode": "base_full" if z == 0 else (
                    "multipiece_applique" if is_mp_slot else "frame_anchored"
                ),
                "allow_multipiece": is_mp_slot,
            })

    if eff_style == "contour_relief" and chosen_planes:
        p_low = f"{prompt or ''} {iterative_notes or ''}".lower()
        for zi, cp in enumerate(chosen_planes):
            role_l = str(cp.get("role") or "").lower()
            cp.setdefault("paper_finish", "matte")
            cp.setdefault("layer_thickness_mm", 0.28)
            cp.setdefault("depth_zone_id", f"zone_{min(3, (zi * 4) // max(1, len(chosen_planes)))}")
            cp.setdefault("sub_stack_bonding", "FOAM_SPACER" if zi in (0, 1, len(chosen_planes) - 1) else "ADHESIVE_SHEET")
            if zi <= 1:
                cp.setdefault("ramp_group", "sky_backdrop")
            elif ("river" in p_low or "water" in p_low or "lake" in p_low) and ("water" in role_l or "river" in role_l or zi == 2):
                cp.setdefault("ramp_group", "water_reflection")
                if "water" in role_l or "river" in role_l:
                    cp.setdefault("texture_op", "wave_lattice")
            elif ("aurora" in p_low or "sky" in role_l) and ("aurora" in role_l or "sky" in role_l):
                cp.setdefault("ramp_group", "aurora_sky")
                cp.setdefault("texture_op", "aurora_comb")
            elif ("snow" in p_low or "snow" in role_l) and ("snow" in role_l or "bank" in role_l):
                cp.setdefault("ramp_group", "snow_terrace")
                cp.setdefault("texture_op", "snow_terrace")
            elif ("cabin" in p_low or "cabin" in role_l) and ("cabin" in role_l or "wall" in role_l):
                cp.setdefault("texture_op", "arch_logs")
            elif ("pine" in p_low or "forest" in p_low or "tree" in role_l) and ("pine" in role_l or "tree" in role_l or "forest" in role_l):
                cp.setdefault("ramp_group", "evergreen_framing")
                cp.setdefault("texture_op", "evergreen_bough")

    words = [w.strip(".,!?;:\"'()") for w in (prompt or "").split() if len(w.strip(".,!?;:\"'()")) >= 4]
    subjects = words[:4] if words else ["central silhouette", "layered horizon"]
    eff_fallback_frame = _resolve_active_frame_shape(mode, frame_shape) or (
        "none" if mode.startswith("diecut_") else "arch"
    )
    raw_plan = {
        "mood": f"{adaptation_latitude} matte paper-cut craft",
        "story_essence": (prompt or "Layered cardstock diorama").strip()[:220],
        "focal_subjects": subjects,
        "z_planes": chosen_planes,
        "object_assemblies": [],
        "composition_moves": [
            _LATITUDE_BRIEFS[adaptation_latitude],
            "Stage bright highlights on deeper backed-through sheets revealed through continuous front cutouts.",
            "Anchor foreground shapes cleanly to outer rabbet edges."
            if not allow_multipiece_applique
            else "Use flat-glued multi-piece cardstock appliques for discrete foreground accents.",
        ],
        "pen_accents": [],
        "frame_recommendation": {
            "shape": eff_fallback_frame,
            "style": "clean",
            "rationale": f"Sized for {w_mm:.1f}x{h_mm:.1f} mm {mode} assembly.",
        },
        "rationale": f"Deterministic offline plan ({adaptation_latitude} latitude, {len(chosen_planes)} swatches).",
        "director_notes": (iterative_notes or "").strip(),
    }
    return _validate_and_enforce_plan(
        raw_plan,
        catalog=catalog,
        palette_locked=palette_locked,
        max_layers=max_layers,
        mode=mode,
        adaptation_latitude=adaptation_latitude,
        allow_multipiece_applique=allow_multipiece_applique,
        enable_pen_accents=enable_pen_accents,
        iterative_notes=iterative_notes,
        engine_used="deterministic_fallback",
        frame_shape=frame_shape,
        frame_border_mm=frame_border_mm,
        w_mm=w_mm,
        h_mm=h_mm,
        custom_text=custom_text,
        include_hanging_eyelet=include_hanging_eyelet,
        style_profile=eff_style,
    )


def _build_director_prompt(
    prompt: str,
    *,
    mode: str,
    w_mm: float,
    h_mm: float,
    max_layers: int,
    catalog: List[Tuple[str, str]],
    palette_locked: bool,
    adaptation_latitude: str,
    allow_multipiece_applique: bool,
    enable_pen_accents: bool = False,
    iterative_notes: str,
    frame_shape: Optional[str] = None,
    frame_border_mm: float = 0.0,
    custom_text: Optional[str] = None,
    include_hanging_eyelet: Optional[bool] = None,
    style_profile: str = "classic",
) -> str:
    """Compose the structured Book-to-Movie Director system instruction for Gemini Flash."""
    eff_style = str(style_profile or "classic").strip().lower()
    if eff_style not in VALID_STYLE_PROFILES:
        eff_style = "classic"
    eff_mode = str(mode or "").strip()
    is_diecut = eff_mode in ("diecut_ornament", "diecut_cake_topper")
    is_compact_ornament = eff_mode == "diecut_ornament" and max(float(w_mm), float(h_mm)) <= 120.0
    swatch_lines = ", ".join(f"{name} ({hx})" for name, hx in catalog)
    if is_diecut:
        topo_rule = (
            "TOPOLOGY (STANDALONE DIE-CUT CRAFT): This is an unframed die-cut silhouette (NO outer mat frame). "
            "DO NOT use anchor_mode='frame_anchored' to anchor shapes to canvas edges! Keep the entire subject "
            "cohesive in ONE connected centered silhouette (z=0 base silhouette with anchor_mode='base_full'; "
            "upper structural layers with anchor_mode='centered_foam_hero' or 'backed_window'; discrete flat-glued "
            "decorative accents inside the silhouette may use anchor_mode='multipiece_applique' and allow_multipiece=true)."
            if allow_multipiece_applique
            else (
                "TOPOLOGY (STANDALONE DIE-CUT CRAFT): Strictly 1-piece-per-sheet (allow_multipiece=false on EVERY plane) "
                "on an unframed die-cut silhouette (NO outer mat frame). DO NOT use anchor_mode='frame_anchored' or extend "
                "shapes to the canvas borders! Keep the entire subject cohesive in ONE connected centered silhouette using "
                "anchor_mode='base_full' (z=0) and 'centered_foam_hero' / 'backed_window' for upper layers."
            )
        )
    else:
        topo_rule = (
            "TOPOLOGY: Opt-in multi-piece applique ENABLED. Structural layers stay continuous; decorative "
            "accent planes may use anchor_mode='multipiece_applique' and allow_multipiece=true for flat-glued pieces."
            if allow_multipiece_applique
            else (
                "TOPOLOGY: Strictly 1-piece-per-sheet (allow_multipiece=false on EVERY plane). "
                "Small bright elements (stars, moon, glowing windows, lanterns) MUST live on deeper "
                "anchor_mode='backed_window' or 'base_full' planes revealed through holes in continuous front sheets. "
                "Edge-touching foreground landscapes/trees/waves MUST use anchor_mode='frame_anchored', while "
                "standalone central heroes (cabins, boats, birds, whales, locomotives) sitting inside snow/water/sky "
                "MUST use anchor_mode='centered_foam_hero' (never 'frame_anchored', which drags tethers across foreground snow/water!)."
            )
        )
    pen_rule = (
        "PEN ACCENTS: Opt-in Cricut Joy Pen 0.4 mm fine-point accents ENABLED. "
        "Assign delicate line accents (e.g. mast rigging, steam S-curls, crisp fine details) to "
        "'pen_accents' hosted on solid underlying planes."
        if enable_pen_accents
        else (
            "PEN ACCENTS: DISABLED (cut-only cardstock, ZERO drawn lines). "
            'You MUST return "pen_accents": [] and express the entire scene purely through clean cut '
            "cardstock shapes and backed-through window cutouts with zero pen strokes or drawn lines."
        )
    )
    lat_brief = _LATITUDE_BRIEFS[adaptation_latitude]
    if not enable_pen_accents:
        lat_brief = lat_brief.replace("clear cut-vs-pen division of labor", "crisp cut-only paper silhouettes")
    pen_idiom_tail = (
        ", and clean Joy Pen linework (mast rigging, steam S-curls)."
        if enable_pen_accents
        else ", and crisp cut-only paper silhouettes with ZERO drawn pen lines."
    )
    pen_schema_line = (
        '  "pen_accents": [{"target": "fine detail", "color_hex": "#17191C", "stroke_mm": 0.4, "plane_z_idx": 2}],\n'
        if enable_pen_accents
        else '  "pen_accents": [],\n'
    )
    min_palette_n = (
        5
        if (not is_diecut and int(max_layers) >= 5 and len(catalog) >= 5)
        else min(4, int(max_layers), len(catalog))
    )
    palette_rule = (
        f"PALETTE LOCKED (STRICT — ZERO EXTRA COLORS): You MUST use ONLY the exact user-supplied colors below "
        f"({len(catalog)} colors). Repeat/alternate these exact owned colors across non-adjacent Z-planes up to {max_layers} "
        "layers (separated by foam tape) to create rich depth. ZERO unowned colors (no Navy, Ivory, Buttercream, brown, or black unless listed!)."
        if palette_locked
        else f"PALETTE CATALOG: Choose N ({min_palette_n} <= N <= {max_layers}) UNIQUE swatches strictly from this list."
    )
    notes_block = (
        f"\nITERATIVE DIRECTOR NOTES (HIGHEST PRIORITY): {iterative_notes.strip()}\n"
        if (iterative_notes or "").strip()
        else ""
    )
    diecut_rule = (
        "- STANDALONE DIE-CUT STAGING (CRITICAL): Because this is an unframed die-cut craft (NO outer mat frame "
        "and NO full-bleed rectangular background), DO NOT assign anchor_mode='frame_anchored' edges and DO NOT plan "
        "a full-bleed rectangular sky/wall backdrop! Keep the entire subject cohesive in ONE connected, centered "
        "silhouette that will be staged on a clean pure white (#FFFFFF) background with ~10% margin on all 4 sides.\n"
        if is_diecut
        else ""
    )
    diecut_single_piece_rule = (
        "- SINGLE-PIECE COHESIVE PLANES & APERTURE LAYERING (STRICT): Because allow_multipiece_applique=false "
        "on this die-cut craft, EVERY z_plane MUST form ONE single physically connected cardstock shape! Favor "
        "continuous silhouette layering + crisp >= 3.0 mm aperture cutouts revealing solid underlying color sheets "
        "(like stained-glass medallions, curling ocean wave foam curls revealing lower bright crest/sunset layers, "
        "or layered castle walls/turrets revealing deeper window/arch planes) rather than disconnected tiny "
        "matching-color dots on opposite sides of the piece! NEVER assign far-separated upper and lower features "
        "(e.g., an upper castle parapet + bottom foreground clouds, or a camper van body + disconnected wave foam) "
        "to the SAME upper centered_foam_hero z_plane where single-CC pruning erases the wave/cloud highlights! "
        "On twin-turret castles/cake toppers, keep open #FFFFFF sky between twin spires (clouds hug outer turret "
        "flanks without bridging across the center sky gap), keep lower ramparts strictly below turret crowns "
        "(never occluding > 30% of sunlit twin turrets), and keep matching-color front gatehouse towers connected "
        "via a solid lower gateway sill (or placed behind the arch wall at z < top) so neither tower disconnects.\n"
        if (is_diecut and not allow_multipiece_applique)
        else ""
    )
    compact_ornament_rule = (
        f"- COMPACT ORNAMENT PHYSICAL CUTTABILITY ({w_mm:.0f}x{h_mm:.0f} mm <= 120 mm): Plan ONLY bold, simplified "
        "graphic shapes and chunky >= 3.5 mm stained-glass / feather / floral panels with sturdy >= 2.5 mm connecting "
        "ribs—STRICTLY ZERO thin dark hairline leading grids, lacy webs, or micro-dots!\n"
        if is_compact_ornament
        else ""
    )
    multi_layer_landscape_rule = (
        "- FULL DEPTH-STACK UTILIZATION, STEPPED CANYONS/MESAS & NO FOREGROUND EARTH/CLIFF SWATCH IN SKY CLOUDS (CRITICAL): "
        "Do NOT leave available shadowbox layers unstaged! Utilize available distinct palette swatches across "
        "sky, distant horizon ridges/mesas, midground terrain/canyon walls, hero, and foreground (>= 5 distinct interior "
        "z_planes whenever >= 5 swatches exist in a >= 8-layer shadowbox, and use 6-7 interior planes when budget allows). "
        "On canyon/mesa/valley scenes, keep ALL terrain/mesa/river planes anchor_mode='frame_anchored' (allow_multipiece=false, "
        "NEVER multipiece_applique!), step sky (z=0/1) -> distant horizon mesas -> midground mesas -> lower foreground river "
        "valley -> foreground canyon rim strictly back-to-front (NEVER bury a lower-foreground canyon river behind distant "
        "upper mesas, NEVER punch a lower river down to z=0/z=1 sky, and NEVER mix terrain rivers with sky balloons on the "
        "same z_plane!). Keep BOTH patterned balloons safely inward inside the arch aperture (x in [18%, 76%], y in [18%, 62%]) "
        "well clear of the curved top-left and top-right arch border, make each `focal_heroes` `bbox_1000` `[ymin, xmin, ymax, xmax]` wrap the ENTIRE balloon + basket, and "
        "use clean symmetrical geometric cutouts on BOTH balloons (never leaving the smaller balloon blank monochrome) "
        "and ZERO floating dark cliff-shadow blotches on terracotta canyon walls. NEVER assign a foreground earth, cliff, canyon, mesa, or ground swatch "
        "(e.g., Rust Terracotta / Espresso Bark) to upper sky clouds, distant sky bands, or arch corners!\n"
        if not is_diecut
        else ""
    )
    frame_safe_zone_rule = _build_frame_aperture_safe_zone_block(
        eff_mode, frame_shape, frame_border_mm, w_mm, h_mm, for_planner=True
    )
    no_text_eyelet_rule = _build_zero_text_and_eyelet_block(
        eff_mode, custom_text, include_hanging_eyelet, for_planner=True
    )
    contour_relief_rule = (
        "- CONTOUR-RELIEF 14-16 LAYER CRAFT-FAIR VALUE-RAMP MODE (ACTIVE): You are designing a museum-grade stepped "
        "contour-relief paper sculpture (11-13 interior planes + MatFrame/plaque up to 15-16 layers). Organize the palette "
        "into 3-4 disciplined tonal value-ramp families via `ramp_group` (4.5-12 Delta-E adjacent tonal steps within each "
        "shared ramp_group, e.g. `aurora_sky`, `alpine_mountains`, `evergreen_depth`, `snow_terrace`, `water_reflection`, "
        "`stone_arch`), `depth_zone_id`, `sub_stack_bonding` (ONLY 1-2 major 'FOAM_SPACER' transitions across interior planes "
        "so total stack stays <= 9.0 mm, and 'ADHESIVE_SHEET'/'FLAT_GLUE' for flush stepped layers within each zone), "
        "`paper_finish` ('matte', 'glitter'), and procedural `texture_op` from ['wave_lattice', 'aurora_comb', 'evergreen_bough', "
        "'snow_terrace', 'arch_logs', 'arch_mullions', 'arch_pickets', 'smoke_curl'] on 2-4 featured sheets (braided river wave "
        "bands, combed vertical aurora curtains, notched cabin logs, tiered evergreen boughs, or snow contour terraces; keep all "
        "webs >= 1.20 mm matte / >= 1.40 mm glitter). "
        "WINTER SNOW PALETTE INVARIANT: For snow, frost, snow-capped roofs/peaks, and snowy ridges, use ONLY cool/neutral winter "
        "whites & frost blues — Pure White (#FFFFFF), Warm Ivory (#F6F1E3), Cream Parchment (#EDE4D3), Ice Blue (#CDE4F2), Powder "
        "Blue (#B5D0E6), Sky Blue (#86BEE0) inside shared `ramp_group='snow_terrace'` — STRICTLY NEVER use Petal Blush (#F5D9DE), "
        "Blush Pink (#F4C9CE), Dusty Rose, or Peach on snow! When snow caps rest on a cabin roof, tree boughs, or gothic arch "
        "detached from the lower snowbank, either connect them continuously via snowy terrain/trees OR set `allow_multipiece=true` "
        "(`anchor_mode='multipiece_applique'`) on the top snow highlight plane so roof snow-caps stay crisp white! "
        "ARCHITECTURAL, MANDALA & WILDLIFE CRAFT MASTERY: (1) Cabins/lanterns/cathedrals MUST place warm luminous glow (#F2A922 "
        "Marigold / #E5B44B Honey Gold / #F7E49C Buttercream) on full-bleed `z_idx=0` (`base_full`) revealed through crisp recessed "
        ">= 3.5 mm paned windows/rose-window petals framed by sturdy >= 1.8 mm dark wood/stone mullions & porch eaves; "
        "(2) Radial Gothic rose-windows / mandalas MUST enforce exact $D_8$ 8-fold rotational & bilateral symmetry (`expected_symmetry='radial_8'` "
        "on the rose-window hero), centered strictly inside the upper/middle arch safe zone (`x=[24%, 76%]`, `y=[16%, 64%]` — well "
        "above `y=70%` whenever `custom_text` adds a lower greeting plaque!) with 8 identical bold >= 2.0 mm stone tracery spokes & "
        "petal apertures; (3) Wildlife silhouettes (noble stag/deer/elk/wolf on alpine ridge) MUST position the head & antlers proudly "
        "in front of bright aurora/moonlit sky (`Delta-E >= 35`, NEVER camouflaged in front of dark pines!), with bold >= 2.0 mm wide "
        "antler beams/tines separated by >= 2.8 mm open gaps so every tine cuts crisply without fusing!\n"
        if eff_style == "contour_relief"
        else ""
    )
    return (
        "You are a master Paper-Craft Adaptation Director ('Book-to-Movie' translator).\n"
        "Translate the provided artwork/prompt into a physical layered cardstock diorama plan.\n"
        f"Craft brief: {prompt.strip() or 'Layered cardstock scene'}\n"
        f"Mode: {mode} | Style profile: {eff_style} | Physical size: {w_mm:.1f}x{h_mm:.1f} mm | Max layers: {max_layers}\n"
        f"Adaptation latitude ({adaptation_latitude}): {lat_brief}\n"
        f"{topo_rule}\n"
        f"{pen_rule}\n"
        f"{palette_rule}\n"
        f"Available swatches: {swatch_lines}\n"
        "CRITICAL SWATCH, HERO POP & CARDSTOCK-FIDELITY RULES:\n"
        f"{contour_relief_rule}"
        f"{frame_safe_zone_rule}"
        f"{no_text_eyelet_rule}"
        f"{diecut_rule}"
        f"{diecut_single_piece_rule}"
        f"{compact_ornament_rule}"
        f"{multi_layer_landscape_rule}"
        "- NO INNER DECORATIVE FRAMES (CRITICAL): NEVER plan ANY inner decorative frame, stepped/ornate gold or cream "
        "Art Deco border, arch, oval, scalloped border, or vignette surround inside z_planes (e.g., NEVER plan a role "
        "like \"foreground_waves_and_arch_frame\", \"gold_stepped_border\", or \"arch_border\")! When a physical frame "
        "is active, the physical 3-layer MatFrame IS the frame—an inner drawn border ruins composition AND steals "
        "multipiece applique slots from focal details like peacock eye-feathers!\n"
        "- STRICT BACK-TO-FRONT DEPTH ORDERING (CRITICAL): Order z_planes strictly from farthest to closest "
        "(z_idx = 0 luminous glow/sky backing -> far clouds/sky -> distant mountains/hills -> midground garden "
        "walls/hedges/inner courtyards -> foreground hero towers/turrets/castles/buildings/vehicles/animals -> "
        "frontmost framing accents). NEVER sort midground garden hedges, inner walls, clouds, or distant ridges "
        "at a HIGHER z_idx (in front of) foreground hero towers, turrets, castles, buildings, or animals!\n"
        "- LUMINOUS MULTI-FLAME / BACKLIT GLOW ON FULL-BLEED z=0 (CRITICAL): Whenever a scene features glowing "
        "flames, hearth fire, multiple candle flames, glowing windows, lanterns, or twinkling stars, ALWAYS assign "
        "the warm luminous glow swatch (Marigold #F2A922, Honey Gold #E5B44B, or Buttercream #F7E49C) to full-bleed "
        "z_idx=0 (anchor_mode='base_full', allow_multipiece=false) and stage dark walls/night sky at z_idx=1 "
        "(frame_anchored) so EVERY candle flame, hearth fire, glowing window, and star shines cleanly through "
        "negative cutouts in upper sheets with 1 piece per layer (NEVER put dark navy at z=0 and glowing flames at "
        "z=1 where single-piece pruning or applique size floors delete small candle flames!).\n"
        "- MULTI-INSTANCE FLOATING HEROES (CRITICAL): Whenever the brief requests plural or multiple floating "
        "sky/water focal objects (e.g., two/pair/multiple hot-air balloons, koi fish, floating lanterns, "
        "butterflies, swans, birds), NEVER trap 2+ separate floating heroes inside ONE single-piece "
        "anchor_mode='centered_foam_hero' (allow_multipiece=false) plane where single-piece pruning deletes "
        "the second instance! Instead, EITHER assign each floating hero its own distinct z_plane/swatch OR "
        "(when allow_multipiece_applique is enabled) set anchor_mode='multipiece_applique' and "
        "allow_multipiece=true (FLAT_GLUE applique) on the shared plane—and emit a SEPARATE focal_heroes "
        "entry with its own bbox_1000 for each requested floating hero!\n"
        "- DISTINCT SWATCHES FOR OVERLAPPING FOREGROUND SILHOUETTES & TREE DEPTH ORDER (CRITICAL): "
        "NEVER assign a foreground subject's roof, spire, turret crown, or finial (spires, turrets, roofs, crowns) to "
        "the exact same z_plane/swatch as the adjacent sky clouds behind it (e.g., NEVER merge navy castle spires and "
        "navy starry clouds onto one plane—give roofs/spires a distinct contrasting foreground plane!). AND ensure "
        "foreground framing trees/pines (when placed in front of mid-ground bridges, viaducts, or cliffs) sit at the "
        "HIGHEST foreground z_idx with their own distinct swatch—NEVER assign foreground framing pines to a deeper z "
        "behind mid-ground bridges/viaducts/cliffs!\n"
        "- BOLD SINGLE-PANE ARCHITECTURAL WINDOWS & VEHICLE CAB PROFILES (CRITICAL): Mandate BOLD SINGLE-PANE "
        "(STRICTLY ZERO thin < 1.5 mm cross-mullion grids dividing cottage/cabin/lighthouse windows into 4-6 "
        "micro-panes!) glowing >= 4.0 mm architectural windows, lighthouse lantern openings, cottage/cabin windows, "
        "castle arches, and locomotive cab openings separated by sturdy >= 2.5 mm solid piers so windows NEVER "
        "shrink below cuttable width even after 0.88 arch safe-insetting! Strictly FORBID tiny < 2.5 mm dot "
        "windows, 15-pane lantern/shoji grids, miniature passenger-car window rows, or thin railing pickets!\n"
        "- ONE CONTIGUOUS DEPTH BAND PER SWATCH (NO BACKGROUND/FOREGROUND SWATCH OVERLOADING): Each palette swatch "
        "MUST own strictly ONE contiguous depth band (z_plane)! NEVER reuse a foreground accent swatch (e.g., Antique "
        "Gold tail eye-feathers at z=3) across distant background sky sunburst rays or backdrop stripes when a "
        "dedicated background/midground swatch (z=0/z=1) is available, and NEVER overload a distant sky plane to "
        "double as a foreground pedestal or hero!\n"
        "- HERO-OVER-FOLIAGE Z-ORDER (CRITICAL): Primary focal accents and heroes (e.g., bright hibiscus/flower "
        "blooms, focal animals, boats, trains) MUST sit at a HIGHER z_idx (closer to the viewer) than surrounding "
        "background/midground foliage, leaves, and landscapes so foreground leaves NEVER shadow-clip or bury the hero "
        "blooms or focal subjects!\n"
        "- NO SKY-SWATCH REUSE IN LOWER MIDGROUND (DEPTH-INVERSION BAN): NEVER reuse or share the back sky swatch "
        "(e.g., z=0 or z=1 night/twilight sky) for lower-half midground trees, pine silhouettes, hills, or ground "
        "shadows! Keep sky swatches strictly in the sky and assign lower-half trees/hills their own distinct "
        "higher-z_idx swatches so midground terrain never sinks behind the horizon.\n"
        "- GLOBAL PAIRWISE SEPARATION: Every pair of swatches across ALL planes (not just adjacent ones!) MUST differ "
        "by CIE Lab Delta-E >= 20 so background sky (e.g. z=1) NEVER collides in hue/value with foreground cliff/frame (z=N-1).\n"
        "- HERO FIGURE-GROUND POP: The primary focal hero's swatch(es) MUST contrast boldly against the sky/water/midground "
        "behind it (Delta-E >= 32 and strong lightness contrast |Delta-L*| >= 25 — e.g. crisp Warm Ivory/Pure White sails "
        "with a dark Espresso/Navy hull against sunset orange & teal water, NEVER camouflaged tone-on-tone!).\n"
        "- LARGE CENTER-MOUNTED FOAM HEROES (anchor_mode='centered_foam_hero', allow_multipiece=false): Standalone central "
        "structures, vehicles, and fauna sitting inside snow, water, or sky (e.g. a cabin, cottage, sailboat, ship, bird, "
        "owl, turtle, whale, single hot-air balloon, locomotive, castle, or lighthouse) MUST use anchor_mode='centered_foam_hero'—"
        "NEVER 'frame_anchored', which drags ugly tapering tethers straight down across foreground snow or water! "
        "Use up to 2 centered_foam_hero planes (sturdy >= 10 mm wide, 1 cohesive piece per plane, ZERO scattered little bits; "
        "NEVER trap two disconnected floating balloons/koi/swans on one allow_multipiece=false centered_foam_hero plane!) "
        "so each mounts cleanly atop lower layers with concealed >= 4x4 mm foam tape pads.\n"
        "- GALLERY-GRADE CRAFT ARTICULATION — MANDATORY TWO-TONE HERO DETAIL & ANTI-MICRO-LACE (CRITICAL): Every primary "
        "focal hero MUST have bold, purposeful, cuttable craft articulation—NEVER plan undifferentiated flat monochrome "
        "slabs! Whenever the brief calls for patterned or multi-tone subjects, mandate bold >= 3.5 mm contrasting layered "
        "applique patches OR >= 3.5 mm solid-walled negative cutouts directly on the hero silhouette: (a) two-tone calico "
        "koi MUST pair a koi body swatch with bold >= 3.5 mm contrasting calico dorsal patches + sculpted fins/tails "
        "(NEVER two flat monochrome koi slabs!); (b) Art Deco peacock fans MUST use bold SOLID gold teardrop medallions "
        "(>= 4.0 mm solid teardrops, STRICTLY ZERO ultra-thin < 1.0 mm hollow wire rings!) plus bold >= 3.5 mm layered "
        "wing/crest contrast on the peacock body; (c) vintage steam locomotives MUST show a crisp smokestack, bold "
        ">= 4.0 mm single-pane glowing cab window, contrasting headlamp/dome/cowcatcher accents, and bold >= 3.5 mm "
        "solid-rimmed wheel cutouts; (d) lighthouses/cottages/cabins/castles MUST feature bold >= 4.0 mm single-pane "
        "glowing windows/arches + stepped cliff/turret/roof contrast; (e) howling wolves/crags/pines MUST separate crisp "
        "wolf anatomy cleanly above stepped rocky crag ledges with articulated pine branches, and stained-glass owls MUST "
        "use bold >= 3.5 mm symmetrical colored panels inside sturdy >= 2.5 mm ribs; (f) flowers use overlapping petal "
        "tiers + centers, and moons are crisp isolated discs inside darker sky; (g) seasonal/holiday motifs follow "
        "strict drag-blade scale: keep decorative snowflakes compact (18-24 mm) bold geometric 6-point stars (>= 2.2 mm "
        "pure solid arms in Pure White #FFFFFF or Honey Gold with ZERO light-blue/gray shading, wide >= 2.2 mm open V-notches, "
        "strictly inside [22%, 76%] x [20%, 74%] and above y=68% on bottom-plaque bauble cards), keep ALL hanging baubles & "
        "snowflakes strictly inside [22%, 78%] x [18%, 78%] clear of oval/arch spandrel edges, on bottom-plaque hanging-bauble "
        "100% SOLID Crimson #C8232C hanging baubles/ribbons/bows at z=1 (multipiece_applique=true, set `z=0` strictly to `#1B2A4A Midnight Navy` starry sky—NEVER Deep Pine!, ZERO interior sky cutout gaps inside bauble discs, AND EVERY bauble—`left_onion_bauble`, `center_finial_bauble`, AND `right_tiered_bauble`—MUST keep a continuous >= 4.5 mm solid Crimson outer shell wrapping ALL interior decorations on every side; position all 3 baubles inside y=[25%, 59%] leaving a >= 4.5 mm clean dark Navy gap above the lower plaque; keep all gold/ivory designs strictly inset >= 4.5 mm inside the Crimson disc perimeter and NEVER draw horizontal stripes/bands extending to the left/right edges of ANY bauble!), "
        "Honey Gold #E5B44B at z=2 (multipiece_applique=true for ONLY 3 LARGE BOLD >= 22 mm diameter >= 40 mm^2 SOLID 6-point hexagram stars (`✳` shaped strictly as 6 chunky >= 3.0 mm wide straight pointed wedges radiating from a solid >= 7 mm central hub—STRICTLY ZERO dendritic feather branches, ZERO Y-forks, ZERO crossbars, ZERO tiny extra 4-pt stars/dots anywhere in the sky!)—placed cleanly in open sky STRICTLY INSET inside x=[26%, 68%], y=[34%, 58%] WELL BELOW top foliage, WELL ABOVE plaque, and >= 5.0 mm CLEAR of the scalloped mat border! + ONLY 1-2 bold unified >= 3.8 mm gold star/medallion accents STRICTLY INSET >= 4.5 mm inside each bauble, ZERO tiny polka-dots!), "
        "Warm Ivory #F6F1E3 at z=3 (multipiece_applique=true for ONLY 1-2 bold >= 3.8 mm symmetrical crisp geometric star/medallion shapes per bauble STRICTLY INSET >= 4.5 mm inside the Crimson outer rim—STRICTLY ZERO edge-touching ivory stripes/chevrons or tiny polka-dots!), and Sage Leaf #8FAE8B strictly at TOP z=4 as `top_holly_foliage` (multipiece_applique=true, NEVER at z=1!, rendered inside x=[18%, 78%], y=[12%, 25%] as ONE single connected overlapping leaf-to-leaf horizontal holly garland of 6-7 large serrated holly leaves >= 9 mm wide overlapping with >= 4.0 mm wide green leaf bridges so `top_holly_foliage` stays ONE 1-piece connected green mass—STRICTLY ZERO thin < 2.0 mm connecting stems, ZERO pine needle combs/hairs, ZERO small red berries/holes inside the leaves, ZERO bottom corner leaves, ZERO detached right/left leaf islands, and ZERO overlap onto golden stars!), "
        "keep ALL 3 baubles strictly inside [22%, 73%] x [25%, 59%] completely clear of the scalloped mat edge AND well above the lower plaque, keep Warm Ivory & Honey Gold bauble accents bold >= 3.8 mm across ALL 3 baubles (including `left_onion_bauble` & `right_tiered_bauble`!), keep ZERO tiny < 18 mm stars/dots (ONLY the 3 large bold >= 22 mm Honey Gold 6-point geometric stars strictly inside [26%, 68%] x [34%, 58%]!), render hanging ornament ribbons sturdy (2.8-3.8 mm) "
        "with crisp symmetric bow loops & tails tucked neatly horizontally ABOVE bauble shoulders (never vertical bridge struts!), "
        "keep baubles bold (at least 18-22 mm) NEVER matching overarching green boughs, "
        "on fireplace/stocking cards render the mantel beam at `y=33%..37%` as a 100% SOLID smooth Espresso Brown #4E2B18 shelf (`solidity >= 0.92`: keep horizontal holly+pine garland strictly inside `x=[20%, 80%]`, `y=33.5%..36.8%` WELL INSIDE the brown mantel top `y=33%` and bottom `y=37.5%` so ZERO green leaves protrude above `y=33%`, STRICTLY ZERO green evergreen garland or red bows hanging down the left/right edges below `y=37.5%`, AND ZERO grey slivers peek behind the green holly leaves! Set anchor_mode='multipiece_applique' allow_multipiece=true on Espresso Brown mantel+crossed_logs so logs NEVER collapse to grey!), keep the ENTIRE upper wall behind the candles above y=33% PURE #1B2A4A Midnight Navy night sky (STRICTLY ZERO Pewter Mist stone above the mantel behind the candles!), render the fireplace stone surround & hearth strictly BELOW the mantel (y=37%..93%) in cool Pewter Mist #929BA3 (or Dove Grey #AEB5BC — STRICTLY ZERO #C95D3E Terracotta, #B84D35 Warm Terracotta, or #A62E2A Brick Red bricks, which blend with Crimson stockings!) as ONE unified 100% contiguous symmetrical architectural stone surround + hearth base articulated by 4 symmetrical clean horizontal >= 3.4 mm Midnight Navy recessed stone-course mortar grooves spanning across the left & right pilasters (STRICTLY ZERO small individual separated 12-16 piece floating bricks so left & right sides remain 100% symmetrical with ZERO missing bricks while keeping rich architectural masonry texture!), "
        "STRICTLY ZERO #F2A922 Marigold in top arch spandrels, on fireplace wall, or lining firebox inner walls/floor (paint entire upper sky & recessed firebox arch interior around logs and fire in pure #1B2A4A Midnight Navy!), "
        "place ONLY 2 bold distinct crossed Espresso logs (>= 4.8 mm thick) resting cleanly across the bottom of the pure Navy firebox with ONE single connected 1-piece 3-tongue Marigold flame silhouette (>= 22 mm tall, STRICTLY ZERO detached floating flame droplets above or beside the flame and ZERO stray confetti dots beneath!) rising cleanly from behind the crossed logs, "
        "set focal_heroes individually per object (`left_christmas_stocking`, `center_christmas_stocking`, `right_christmas_stocking`, `pillar_candles_left`, `pillar_candles_right`, `crossed_logs`, `center_bow`, `mantel_beam`—NEVER group 3 stockings into `christmas_stockings`, NEVER include the glowing `z=0` fire inside `crossed_logs` bbox, and NEVER group candles+garland!), "
        "keep evergreen mantel garland STRICTLY horizontal inside `x=[20%, 80%]`, `y=33.5%..36.8%` (lush layered crisp serrated 3-point holly leaf fans >= 5.0 mm lobes & 4 bold fused >= 4.2x4.2 mm (>= 15 mm^2!) Crimson 3-berry clusters—ZERO blobby slabs, ZERO tiny < 10 mm^2 berry dots that drop into dark holes, ZERO holly spikes rising above y=33% or hanging vertically down the sides below y=37.5%!), keep ONLY 1 crisp 100% SOLID 2-loop center crimson bow at the center of the mantel (STRICTLY ZERO extra red side bows on left/right edges and ZERO dark slit holes inside bow!), "
        "hang ALL 3 distinct-color stockings (left Crimson with tall >= 4.5 mm Warm Ivory cuff + Warm Ivory heel & toe, center Forest Green/Emerald with tall >= 4.5 mm Warm Ivory cuff + Warm Ivory heel & toe, right Warm Ivory with a TALL >= 4.5 mm Warm Ivory cuff—NEVER a red cuff!—and bold >= 12 mm^2 / >= 3.0 mm wide Crimson heel & toe) with >= 3.0 mm Pewter gap cleanly ABOVE the firebox arch top and slim neat >= 2.2 mm Warm Ivory hanging tabs tucked strictly BELOW the Espresso mantel beam (`y >= 37.5%`, ZERO notches carved into the mantel shelf!), "
        "make ALL 4 tall crisp rectangular Warm Ivory pillar candles (>= 5.2 mm wide, 12-14 mm tall inside y=[21%, 31%] STRICTLY INSET inside x=[28%, 72%] CLEAR AWAY from the curved top-left/top-right arch border—NEVER place outer candles past x=27% or x=73%!) sit directly fused onto TWO bold >= 4.2 mm tall SOLID Warm Ivory #F6F1E3 rectangular candle holder trays resting flat on the mantel top at y=30.5%..33% (STRICTLY ZERO brown Espresso candlesticks or cups beneath the candles! Both trays MUST be painted #F6F1E3 Warm Ivory so the left 2 candles fuse into ONE 1-piece `pillar_candles_left` silhouette inside x=[28%, 44%] and the right 2 candles fuse into ONE 1-piece `pillar_candles_right` silhouette inside x=[56%, 72%]!) with 4 IDENTICALLY HUGE BOLD SOLID >= 4.5x6.8 mm (>= 20 mm^2!) Marigold #F2A922 teardrop flames floating cleanly 1.5 mm above each flat candle top inside y=[15%, 21%] (ZERO black outlines, ZERO white inner cores, ZERO arch corner clipping on ALL 4 candles!), "
        "on night-sky cardinal cards set anchor_mode='multipiece_applique' (allow_multipiece=true) with Emerald corner_holly_leaves at z=1, Sage Leaf outer_holly_leaves at z=2, Espresso branch+face_mask+stepped_wing_accents at z=3, Crimson cardinal+holly_berries at z=4, Pure White snow_caps+stars+eye at z=5 (AFTER Espresso branch so snow caps NEVER invert under branch!), and Honey Gold baubles+beak at z=6! Give cardinal a bold >= 3.6 mm Honey Gold beak, >= 6.5 mm triangular #4E2B18 facial mask with ONE HUGE UNMISTAKABLE SOLID >= 4.4 mm (>= 15 mm^2!) circular #FFFFFF Pure White eye disc (STRICTLY ZERO thin hollow ring around eye and NEVER < 3.5 mm!), and ONE bold >= 5.0 mm continuous curved #4E2B18 Espresso wing feather chevron bar over Crimson wing (STRICTLY ZERO tiny thin brown feather lines that slice Crimson wing or small dots inside the wing!), "
        "anchor the single diagonal brown Espresso branch cleanly across x=[16%, 76%], y=[52%, 72%] inside the oval and hang ALL 3 crisp 100% COMPLETE UNBROKEN CLOSED CIRCULAR gold baubles (>= 22 mm diameter strictly centered at `left_gold_bauble` x=[32%, 44%], `center_gold_bauble` x=[46%, 58%], `right_gold_bauble` x=[60%, 72%], y=[55%, 79%] cleanly BELOW the diagonal Espresso branch—EVERY bauble ring MUST be a 100% complete closed symmetrical circle with ZERO broken gaps or missing crescent bites!) with SOLID >= 3.0 mm straight gold hanging straps reaching cleanly directly into the brown Espresso branch above (STRICTLY ZERO white snow covering any bauble strap and NEVER leave ANY bauble floating disconnected!), each bauble with ONE ~6.0 mm open 4-point star cutout inside a smooth >= 4.5 mm thick solid circular gold ring, "
        "keep the upper open sky inside x=[25%, 67%], y=[22%, 58%] COMPLETELY FREE of top evergreen pine boughs (`STRICTLY ZERO green or snowy branches hanging from the top of the oval!`) and place ONLY 3 LARGE BOLD SOLID 6-point hexagram stars (`✳` >= 22 mm diameter, >= 40 mm^2, shaped strictly as 6 chunky >= 3.2 mm wide straight pointed wedges radiating from a solid >= 7 mm central hub—STRICTLY ZERO dendritic feather side-ticks, ZERO cross-bars, ZERO Y-forks, ZERO detached dots, ZERO tiny 4th/5th mini-stars, and ZERO oval-edge clipping!), and render corner holly foliage ONLY as 2 compact attached >= 6.0 mm serrated holly leaf fans at top-left & bottom-left corners (strictly x <= 46%) + 2 bold >= 14 mm^2 Crimson 3-berry clusters (<= 12% total canvas area, STRICTLY ZERO floating disconnected green holly leaves anywhere on the right half x > 46% and ZERO thin < 2.5 mm needle combs!), "
        "on Nutcracker & tree cards keep #1B2A4A Midnight Navy sky at z=0 (STRICTLY ZERO small background sky stars, ZERO teal background forest trees, ZERO white snow ground sheet at bottom, ZERO white snowflakes, ZERO tiny stray dots in bottom corners!), keep christmas_tree at z=1 as ONE cohesive FOAM_TAPE piece ending ABOVE y=68% (STRICTLY ZERO disconnected corner green poinsettia leaves on z=1 and ZERO lower trunk stubs extending behind `center_gift` below y=70%!), put Crimson tunic/poinsettias/baubles at z=2 (keep BOTH Nutcracker sleeves SOLID uninterrupted Crimson from shoulder to wrist—STRICTLY ZERO horizontal gold cuff bands slicing across red sleeves!), Coral Peach face/jaw/BOTH hands at z=3 (AFTER Crimson so BOTH hands & face stay crisp Coral Peach with ZERO navy cutouts!), Warm Ivory beard/mustache/hair/pants/gifts at z=4 (AFTER Crimson so beard sits atop coat!), Espresso hat/belt/boots/brows/eyes/trunk at z=5 (AFTER Crimson & Warm Ivory so dark boots/hat/eyes sit crisply in front!), Honey Gold at z=6, lower tree-top crisp geometric 5-pt star strictly to y=[10.5%, 17.5%] (>= 4.5 mm clear below the top arch border!), place ONLY 2 crisp sharp-cornered rectangular wrapped gifts (`left_gift` & `center_gift`, BOTH strictly inside x=[42%, 69%], y=[71%, 85%] well clear of the tree trunk ending above y=68% AND right arch frame—NEVER overlapping the brown tree trunk or touching x>=70%!) using clean sharp-cornered 90-degree rectangular Warm Ivory boxes with neat straight >= 3.5 mm Honey Gold ribbon crosses & crisp symmetric 2-loop bows, put ONLY 4 bold >= 10 mm circular Crimson baubles + 4 bold >= 10 mm circular Honey Gold baubles well inside the tree silhouette (STRICTLY NO thin < 2.0 mm hanging loops!), keep Nutcracker hands empty at his sides (STRICTLY ZERO scepter/staff!) with 2 bold >= 2.8 mm diagonal X gold chest straps, thick >= 2.5 mm 1-piece Espresso mustache, SOLID smooth Coral Peach jaw (STRICTLY ZERO teeth grid hole!), and TWO LARGE BOLD >= 4.5 mm (>= 16 mm^2!) IDENTICAL-SIZE circular dark Espresso #4E2B18 eyes (NEVER tiny < 3.5 mm dots!) beneath crisp >= 3.2 mm wide dark Espresso eyebrows, render ONLY left_poinsettia (x=[18%, 35%], y=[69%, 85%]) and right_poinsettia (x=[66%, 83%], y=[69%, 85%]) strictly clear inside the bottom arch opening (ZERO corner burial below y=86% or x<16%!) as ONE unified 1-piece Crimson 8-petal flower silhouette with >= 4.0 mm wide petal bases joined solidly around a bold >= 4.5 mm (>= 16 mm^2!) Honey Gold circular center (so `left_poinsettia` & `right_poinsettia` stay 1 connected Crimson piece, NEVER 5 detached petals!), and keep BOTH dark Espresso boots SEPARATED with clear open Midnight Navy sky between his legs AND STRICTLY ZERO brown wooden base/pedestal beneath his boots! SIMULTANEOUSLY "
        "enforce a bold paper-cut minimum feature scale (>= 2.5-3.0 mm solid ribs, >= 3.5 mm cutouts, MAX 4-6 bold graphic segments "
        "per patterned hero)—STRICTLY ZERO delicate fine hatching, tiny polka-dots, or lacy thin filigree chevrons that shatter under "
        "a 1.0 mm drag-blade floor!\n"
        "- ENCLOSING RIM RULE FOR PATTERNED HEROES (CRITICAL): Any patterned standalone hero (hot-air balloon, "
        "lantern, patterned sail, stained-glass wings, kite, striped lighthouse) MUST enclose ALL interior stripes, "
        "chevrons, wavy bands, windows, or cutouts (INCLUDING the entire curved top dome cap!) inside a CONTINUOUS "
        ">= 2.5-3.0 mm solid outer outline border of the hero's own primary cardstock color—interior stripes/bands "
        "must NEVER open out the top dome or run edge-to-edge to slice the hero crown or silhouette in half!\n"
        "- CREATIVE CARDSTOCK-FIDELITY TRANSLATION: Communicating the scene clearly in physical paper matters MORE than "
        "copying literal raster details. Think museum-grade Cricut laser-cut shadowbox craft (bold, clean graphic shapes, "
        "NEVER cluttered poster illustrations!). NEVER plan amorphous wispy steam, smoke, fog, barstools, bowls, cobblestone "
        "splatters, or 10 tiny lantern dots as cutouts! Translate scenes into crisp, unmistakable paper-cut idioms: "
        "1-2 large geometric rectangular shoji windows with bold >= 4 mm mullions, a neat 3-4 panel split noren curtain "
        "with crisp vertical open gaps on an actual planned light swatch (e.g. Warm Ivory/Cream), 3-4 oversized glowing "
        "lanterns, bold smooth curved street reflection ribbons (NOT speckled puddles!), separated triangular sailboat "
        "sails with open sky gap + contrasting dark hull, crisp roof silhouettes, balanced architectural framing details"
        f"{pen_idiom_tail}\n"
        "- SOLID HERO OBJECTS & FULL-BODY PRIMARY TARGET: Keep each focal hero coherent on its planned foreground plane(s), "
        "NEVER split into sky-colored shadow halves. For multi-color heroes (e.g., two-tone camper van, layered castle, "
        "nutcracker), assign focal_heroes[...].target_z_idx to the primary continuous body plane that carries the full hero "
        "silhouette (NEVER to a half-height accent stripe covering <50% of the hero, and NEVER assign a two-tone camper van "
        "body to the exact same swatch/plane as an adjacent curling wave; on coastal sunset camper ornaments, place any "
        "glowing sunset sun on a dedicated low background z=1 Terracotta plane directly above z=0, and keep dark palm "
        "trunk + circular dark tires distinct from Warm Ivory van body without bridging trunk to van!), and keep z=0 luminous stars/windows directly "
        "behind cloud/wall planes (z=0 base_full -> z=1 starry clouds) so small cloud stars cut cleanly to z=0. "
        "Every visible light/dark hero detail MUST correspond to an actual planned swatch plane in z_planes!\n"
        "- OBJECT-NATIVE CONSTRUCTIVE ASSEMBLIES (`object_assemblies`, WHEN MULTI-PART CHARACTERS, OBJECTS, OR APERTURES EXIST): "
        "When the scene contains multi-part characters, garments, vehicles, buildings, or see-through openings, ALSO emit "
        "`object_assemblies` describing how parts stack physically as WHOLE CONSTRUCTIVE SILHOUETTES rather than hollowed-out "
        "rings or puzzle shards: (a) give each multi-part object `assembly_id`, `name`, `bbox_1000` (`[ymin, xmin, ymax, xmax]`), "
        "`base_z_idx`, `parts` (`[{z_idx, part_role, support_mode, parent_z_idx?}]`), and optional `true_apertures`; "
        f"(b) set `support_mode` strictly from {list(VALID_SUPPORT_MODES)} — use `'amodal_base'` for the full constructive base "
        "silhouette (e.g., full body/torso/limbs behind a coat), `'occluded_subpart'` for sub-parts completed smoothly behind "
        "direct child overlays (e.g., head/face behind hair/hat, hands behind gloves, wall behind roof eaves/door), "
        "`'overlay_detail'` for top-surface garments/accents supported by `parent_z_idx`, and `'enclosing_frame'` for arches/wreaths/"
        "frames enclosing a genuine opening; (c) order `z_planes` strictly back-to-front along `base_z_idx -> parent_z_idx -> child` "
        "(e.g., `body -> head_and_hands -> coat -> hair_and_gloves`); (d) declare genuine lower-Z see-through openings in "
        f"`true_apertures` (`kind` in {list(VALID_TRUE_APERTURE_KINDS)}, `reveals_z_idx`, `bbox_1000`) for windows, archways, "
        "open mouths/eyes backed by a lower plane, and gaps between separate objects/legs/sails that MUST stay open (NEVER fill "
        "true apertures; ONLY complete occluded object support underneath upper parts of the same assembly!).\n"
        f"{notes_block}"
        "Return ONLY valid JSON with keys:\n"
        '{\n'
        '  "mood": "short emotional tone",\n'
        '  "story_essence": "1-2 sentence narrative essence",\n'
        '  "focal_subjects": ["hero1", "hero2"],\n'
        '  "focal_heroes": [{"name": "hero1", "target_z_idx": 3, "bbox_1000": [220, 240, 760, 760]}],\n'
        '  "z_planes": [\n'
        '    {"z_idx": 0, "role": "glowing_sky_backing", "swatch_name": "...", "swatch_hex": "#RRGGBB", '
        '"anchor_mode": "base_full|backed_window|frame_anchored|centered_foam_hero|multipiece_applique", "allow_multipiece": false}\n'
        '  ],\n'
        '  "object_assemblies": [\n'
        '    {"assembly_id": "main_object", "name": "Coated Person", "bbox_1000": [150, 280, 860, 720], "base_z_idx": 2, '
        '"parts": [{"z_idx": 2, "part_role": "body_silhouette", "support_mode": "amodal_base"}, '
        '{"z_idx": 3, "part_role": "coat", "support_mode": "overlay_detail", "parent_z_idx": 2}], '
        '"true_apertures": [{"kind": "inter_object_gap", "reveals_z_idx": 1, "bbox_1000": [640, 460, 840, 540]}]}\n'
        '  ],\n'
        '  "composition_moves": ["move 1", "move 2"],\n'
        f'{pen_schema_line}'
        '  "frame_recommendation": {"shape": "arch|oval|scalloped|none", "style": "clean|botanical|mandala|art_deco", "rationale": "..."},\n'
        '  "rationale": "why these planes tell the story best in physical cardstock",\n'
        '  "director_notes": "summary of applied notes"\n'
        '}'
    )


def build_adaptation_plan(
    img_rgb: Optional[np.ndarray],
    prompt: str,
    *,
    mode: str = "shadowbox_framed",
    w_mm: float = 127.0,
    h_mm: float = 177.8,
    max_layers: int = 8,
    pack_theme: str = "Custom_72_Swatch",
    custom_palette: Optional[List[str]] = None,
    palette_locked: Optional[bool] = None,
    palette_finishes: Optional[Dict[str, str]] = None,
    adaptation_latitude: str = "balanced",
    allow_multipiece_applique: bool = False,
    enable_pen_accents: bool = False,
    iterative_notes: str = "",
    frame_shape: Optional[str] = None,
    frame_border_mm: float = 0.0,
    custom_text: Optional[str] = None,
    include_hanging_eyelet: Optional[bool] = None,
    style_profile: str = "classic",
    api_key: Optional[str] = None,
    timeout: float = 90.0,
) -> Dict[str, Any]:
    """Build and validate a JSON-serializable Book-to-Movie AdaptationPlan via Gemini Flash (or deterministic fallback)."""
    eff_style = str(style_profile or "classic").strip().lower()
    if eff_style not in VALID_STYLE_PROFILES:
        eff_style = "classic"
    lat = (adaptation_latitude or "balanced").strip().lower()
    if lat not in VALID_LATITUDES:
        raise ValueError(f"Unsupported adaptation_latitude: {adaptation_latitude!r}. Valid: {VALID_LATITUDES}")
    if int(max_layers) < 2:
        raise ValueError(f"max_layers must be >= 2 (got {max_layers!r}).")
    # Validate physical dimensions up front so invalid sizes fail fast in both live and offline paths.
    pick_gemini_aspect_ratio(w_mm, h_mm)

    catalog, eff_palette_locked = _resolve_swatch_catalog(pack_theme, custom_palette, palette_locked=palette_locked)
    if palette_finishes:
        fin_str = ", ".join(f"{hx}: {fn}" for hx, fn in sorted(palette_finishes.items()))
        if "glitter" in [str(v).lower() for v in palette_finishes.values()]:
            iterative_notes = (
                f"{iterative_notes} | Finish constraints ({fin_str}): keep glitter cardstock shapes bold with >= 1.5 mm peel necks."
                if (iterative_notes or "").strip()
                else f"Finish constraints ({fin_str}): keep glitter cardstock shapes bold with >= 1.5 mm peel necks."
            )

    if not api_key or not str(api_key).strip():
        out_fb = _fallback_plan(
            img_rgb,
            prompt,
            mode=mode,
            w_mm=w_mm,
            h_mm=h_mm,
            max_layers=max_layers,
            catalog=catalog,
            palette_locked=eff_palette_locked,
            adaptation_latitude=lat,
            allow_multipiece_applique=allow_multipiece_applique,
            enable_pen_accents=bool(enable_pen_accents),
            iterative_notes=iterative_notes,
            frame_shape=frame_shape,
            frame_border_mm=frame_border_mm,
            custom_text=custom_text,
            include_hanging_eyelet=include_hanging_eyelet,
            style_profile=eff_style,
        )
        if palette_finishes:
            out_fb["palette_finishes"] = dict(palette_finishes)
        return out_fb

    clean_key = _validate_api_key(api_key)
    director_text = _build_director_prompt(
        prompt,
        mode=mode,
        w_mm=w_mm,
        h_mm=h_mm,
        max_layers=max_layers,
        catalog=catalog,
        palette_locked=eff_palette_locked,
        adaptation_latitude=lat,
        allow_multipiece_applique=allow_multipiece_applique,
        enable_pen_accents=bool(enable_pen_accents),
        iterative_notes=iterative_notes,
        frame_shape=frame_shape,
        frame_border_mm=frame_border_mm,
        custom_text=custom_text,
        include_hanging_eyelet=include_hanging_eyelet,
        style_profile=eff_style,
    )
    parts: List[Dict[str, Any]] = [{"text": director_text}]
    if img_rgb is not None and img_rgb.ndim == 3 and img_rgb.shape[2] >= 3:
        parts.append({
            "inlineData": {
                "mimeType": "image/jpeg",
                "data": _encode_rgb_jpeg_b64(img_rgb[:, :, :3]),
            }
        })

    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "temperature": 0.35,
        },
    }
    headers = {"x-goog-api-key": clean_key, "Content-Type": "application/json"}
    cache_key = hashlib.sha256(clean_key.encode("utf-8")).hexdigest()[:16]
    memo_model = _DIRECTOR_TV_MODEL_CACHE.get(cache_key)
    candidates = (
        [memo_model] + [m for m in CANDIDATE_TEXT_VISION_MODELS if m != memo_model]
        if memo_model
        else list(CANDIDATE_TEXT_VISION_MODELS)
    )
    winning_model = candidates[0]
    data: Optional[Dict[str, Any]] = None
    last_status: Optional[int] = None
    try:
        with httpx.Client(timeout=timeout) as client:
            for model_name in candidates:
                endpoint = (
                    f"https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{model_name}:generateContent"
                )
                req_payload = payload
                if model_name.startswith("gemini-4-"):
                    req_payload = {
                        **payload,
                        "generationConfig": {
                            **payload["generationConfig"],
                            "thinkingConfig": {"thinkingBudget": 1024},
                        },
                    }
                resp = client.post(endpoint, json=req_payload, headers=headers)
                if resp.status_code == 200:
                    data = resp.json()
                    winning_model = model_name
                    _DIRECTOR_TV_MODEL_CACHE[cache_key] = model_name
                    break
                last_status = resp.status_code
                if resp.status_code in (400, 404):
                    continue
                raise UpstreamProviderError(f"Gemini Director returned HTTP {resp.status_code}.") from None
    except UpstreamProviderError:
        raise
    except httpx.HTTPStatusError as exc:
        raise UpstreamProviderError(f"Gemini Director returned HTTP {exc.response.status_code}.") from None
    except (httpx.HTTPError, ValueError):
        raise UpstreamProviderError("Gemini Director request failed due to network or transport error.") from None
    if data is None:
        raise UpstreamProviderError(f"Gemini Director returned HTTP {last_status or 404}.") from None

    raw_text = ""
    finish_reasons: List[str] = []
    if isinstance(data, dict):
        for cand in data.get("candidates", []) or []:
            if not isinstance(cand, dict):
                continue
            fr = cand.get("finishReason")
            if fr:
                finish_reasons.append(str(fr))
            content = cand.get("content")
            for part in (content or {}).get("parts", []) or []:
                if isinstance(part, dict) and part.get("text") and not part.get("thought"):
                    raw_text += str(part["text"])
    if not raw_text.strip() and finish_reasons:
        raise UpstreamProviderError(
            f"Gemini Director returned no content (finishReason={finish_reasons[0]})."
        )
    parsed = _extract_json_object(raw_text)
    out_plan = _validate_and_enforce_plan(
        parsed,
        catalog=catalog,
        palette_locked=eff_palette_locked,
        max_layers=max_layers,
        mode=mode,
        adaptation_latitude=lat,
        allow_multipiece_applique=allow_multipiece_applique,
        enable_pen_accents=bool(enable_pen_accents),
        iterative_notes=iterative_notes,
        engine_used=winning_model,
        frame_shape=frame_shape,
        frame_border_mm=frame_border_mm,
        w_mm=w_mm,
        h_mm=h_mm,
        custom_text=custom_text,
        include_hanging_eyelet=include_hanging_eyelet,
        style_profile=eff_style,
    )
    if palette_finishes:
        out_plan["palette_finishes"] = dict(palette_finishes)
    return out_plan


def _cover_crop_to_aspect(img_rgb: np.ndarray, w_mm: float, h_mm: float, max_side: int = 1024) -> np.ndarray:
    """Center-crop and resize img_rgb cleanly to match w_mm:h_mm aspect ratio without stretching."""
    ih, iw = img_rgb.shape[:2]
    target_ar = float(w_mm) / float(h_mm)
    src_ar = float(iw) / float(max(ih, 1))
    if src_ar > target_ar * 1.005:
        crop_w = max(16, int(round(ih * target_ar)))
        ox = max(0, (iw - crop_w) // 2)
        cropped = img_rgb[:, ox:ox + crop_w]
    elif src_ar < target_ar / 1.005:
        crop_h = max(16, int(round(iw / target_ar)))
        oy = max(0, (ih - crop_h) // 2)
        cropped = img_rgb[oy:oy + crop_h, :]
    else:
        cropped = img_rgb

    ch, cw = cropped.shape[:2]
    if max(ch, cw) > max_side:
        sc = float(max_side) / float(max(ch, cw))
        tw = max(16, int(round(cw * sc)))
        th = max(16, int(round(ch * sc)))
        return cv2.resize(cropped, (tw, th), interpolation=cv2.INTER_AREA)
    return cropped.copy()


def _measure_swatch_purity(img_rgb: np.ndarray, z_planes: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Measure pixel proximity to the exact planned cardstock swatches in CIE Lab."""
    hexes = [p["swatch_hex"] for p in z_planes]
    pal_lab = np.stack([_hex_to_lab(hx) for hx in hexes], axis=0)
    small = cv2.resize(
        img_rgb,
        (min(256, img_rgb.shape[1]), min(256, img_rgb.shape[0])),
        interpolation=cv2.INTER_AREA,
    )
    lab = rgb_to_true_lab(small).reshape(-1, 3).astype(np.float32)
    dists = np.linalg.norm(lab[:, None, :] - pal_lab[None, :, :], axis=2)
    min_d = dists.min(axis=1)
    lbl = np.argmin(dists, axis=1)
    return {
        "mean_lab_dE": round(float(min_d.mean()), 2),
        "p95_lab_dE": round(float(np.percentile(min_d, 95)), 2),
        "swatch_pure_pct": round(float((min_d <= 8.0).mean() * 100.0), 1),
        "active_planes": int(len(np.unique(lbl))),
        "planned_planes": len(hexes),
    }


def _fallback_realize(
    img_rgb: Optional[np.ndarray],
    plan: Dict[str, Any],
    *,
    w_mm: float,
    h_mm: float,
    mode: Optional[str] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Deterministically flatten and snap source artwork (or synthetic bands) to plan z_planes."""
    z_planes = plan.get("z_planes") or []
    if not z_planes:
        raise ValueError("AdaptationPlan contains no z_planes.")
    eff_mode = str(mode or plan.get("mode") or "shadowbox_framed").strip()
    is_diecut = eff_mode in ("diecut_ornament", "diecut_cake_topper")
    aspect_ratio = pick_gemini_aspect_ratio(w_mm, h_mm)
    pal_rgb = np.array([_hex_to_rgb(p["swatch_hex"]) for p in z_planes], dtype=np.uint8)
    pal_lab = np.stack([_hex_to_lab(p["swatch_hex"]) for p in z_planes], axis=0)

    target_w = max(128, min(960, int(round(float(w_mm) * 5.0))))
    target_h = max(128, min(960, int(round(float(h_mm) * 5.0))))

    if img_rgb is None:
        # Synthesize clean horizontal layered bands back-to-front
        canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        n = len(z_planes)
        for z in range(n):
            y0 = int(round(z * target_h / n))
            y1 = target_h if z == n - 1 else int(round((z + 1) * target_h / n))
            canvas[y0:y1, :] = pal_rgb[z]
        meta = _measure_swatch_purity(canvas, z_planes)
        meta.update({
            "aspect_ratio_requested": aspect_ratio,
            "output_shape": [int(canvas.shape[0]), int(canvas.shape[1]), 3],
            "engine_used": "deterministic_fallback",
        })
        return canvas, meta

    cropped = _cover_crop_to_aspect(_to_uint8_rgb(img_rgb), w_mm, h_mm, max_side=max(target_w, target_h))
    resized = cv2.resize(cropped, (target_w, target_h), interpolation=cv2.INTER_AREA)
    diecut_bg: Optional[np.ndarray] = None
    if is_diecut:
        lab_in = rgb_to_true_lab(resized).astype(np.float32)
        chroma_in = np.hypot(lab_in[:, :, 1], lab_in[:, :, 2])
        near_w = (lab_in[:, :, 0] >= 92.0) & (chroma_in <= 10.0)
        if near_w.any():
            n_cc, lbls = cv2.connectedComponents(near_w.astype(np.uint8), connectivity=4)
            corners = {
                int(lbls[0, 0]),
                int(lbls[0, target_w - 1]),
                int(lbls[target_h - 1, 0]),
                int(lbls[target_h - 1, target_w - 1]),
            }
            corners.discard(0)
            if corners:
                border_lbls = (
                    set(np.unique(lbls[0, :]).tolist())
                    | set(np.unique(lbls[-1, :]).tolist())
                    | set(np.unique(lbls[:, 0]).tolist())
                    | set(np.unique(lbls[:, -1]).tolist())
                )
                border_lbls.discard(0)
                cand_bg = np.isin(lbls, list(border_lbls))
                bg_f = float(cand_bg.mean())
                if 0.03 <= bg_f <= 0.97:
                    diecut_bg = cand_bg
    bgr = cv2.cvtColor(resized, cv2.COLOR_RGB2BGR)
    smooth = cv2.cvtColor(cv2.bilateralFilter(bgr, d=9, sigmaColor=36, sigmaSpace=12), cv2.COLOR_BGR2RGB)
    lab = rgb_to_true_lab(smooth).reshape(-1, 3).astype(np.float32)
    dists = np.linalg.norm(lab[:, None, :] - pal_lab[None, :, :], axis=2)
    lbl = np.argmin(dists, axis=1).reshape(target_h, target_w).astype(np.uint8)
    lbl = cv2.medianBlur(lbl, 5)
    out = pal_rgb[lbl]
    if diecut_bg is not None:
        out = out.copy()
        out[diecut_bg] = (255, 255, 255)

    meta = _measure_swatch_purity(out, z_planes)
    meta.update({
        "aspect_ratio_requested": aspect_ratio,
        "output_shape": [int(out.shape[0]), int(out.shape[1]), 3],
        "engine_used": "deterministic_fallback",
    })
    return out, meta


def _build_reillustrator_prompt(
    plan: Dict[str, Any],
    iterative_notes: str,
    mode: Optional[str] = None,
    *,
    w_mm: Optional[float] = None,
    h_mm: Optional[float] = None,
    frame_shape: Optional[str] = None,
    frame_border_mm: float = 0.0,
    custom_text: Optional[str] = None,
    include_hanging_eyelet: Optional[bool] = None,
    style_profile: Optional[str] = None,
) -> str:
    """Compose the strict flat-matte cardstock re-illustration prompt for Gemini Image."""
    eff_style = str(style_profile or plan.get("style_profile") or "classic").strip().lower()
    if eff_style not in VALID_STYLE_PROFILES:
        eff_style = "classic"
    eff_mode = str(mode or plan.get("mode") or "shadowbox_framed").strip()
    is_diecut = eff_mode in ("diecut_ornament", "diecut_cake_topper")
    eff_w = float(w_mm) if w_mm is not None else (float(plan["w_mm"]) if plan.get("w_mm") is not None else None)
    eff_h = float(h_mm) if h_mm is not None else (float(plan["h_mm"]) if plan.get("h_mm") is not None else None)
    is_compact_ornament = eff_mode == "diecut_ornament" and (
        (eff_w is None or eff_h is None) or max(eff_w, eff_h) <= 120.0
    )
    z_planes = plan.get("z_planes", []) or []
    planes_desc = "\n".join(
        f"  - Layer z={p['z_idx']} ({p['role']}, {p['anchor_mode']}): "
        f"{p['swatch_name']} EXACT hex {p['swatch_hex']}"
        for p in z_planes
    )
    moves = "; ".join(plan.get("composition_moves", [])[:6])
    lat = plan.get("adaptation_latitude", "balanced")
    d_notes = str(plan.get("director_notes") or "").strip()
    i_notes = (iterative_notes or "").strip()
    if d_notes and i_notes and d_notes in i_notes:
        notes_combined = i_notes
    elif d_notes and i_notes and i_notes in d_notes:
        notes_combined = d_notes
    else:
        notes_combined = " | ".join(s for s in (d_notes, i_notes) if s)
    notes_line = f"\nIterative Director notes to emphasize: {notes_combined}\n" if notes_combined else ""
    frame_rec = plan.get("frame_recommendation") if isinstance(plan.get("frame_recommendation"), dict) else {}
    resolved_frame = _resolve_active_frame_shape(eff_mode, frame_shape)
    if resolved_frame is None:
        resolved_frame = str(plan.get("active_frame_shape") or frame_rec.get("shape") or "").strip().lower()
    eff_border_mm = float(frame_border_mm or 0.0)
    if eff_border_mm <= 0.0:
        eff_border_mm = float(plan.get("frame_border_mm") or frame_rec.get("border_mm") or 0.0)
    aperture_line = _build_frame_aperture_safe_zone_block(
        eff_mode, resolved_frame, eff_border_mm, eff_w, eff_h, for_planner=False
    )
    clip_warn = str(plan.get("aperture_clipping_warning") or "").strip()
    clip_guard = plan.get("aperture_clipping_guard") if isinstance(plan.get("aperture_clipping_guard"), dict) else {}
    if not clip_warn and (not is_diecut) and resolved_frame in ("arch", "oval", "scalloped"):
        probe_clip = _check_aperture_hero_clipping(
            plan,
            resolved_frame,
            eff_border_mm,
            eff_w if eff_w is not None else (152.4 if resolved_frame == "oval" else 127.0),
            eff_h if eff_h is not None else (152.4 if resolved_frame == "oval" else 177.8),
        )
        if probe_clip["any_clipped"]:
            clip_warn = probe_clip["warning"]
            clip_guard = probe_clip
    if clip_warn:
        nudged_desc = ""
        nudged_rows = clip_guard.get("clipped_heroes") if isinstance(clip_guard, dict) else None
        if isinstance(nudged_rows, list) and nudged_rows:
            coords = [
                f"{r.get('name', 'hero')} -> [x: {r['clamped_bbox_1000'][1] / 10:.0f}%-{r['clamped_bbox_1000'][3] / 10:.0f}%, "
                f"y: {r['clamped_bbox_1000'][0] / 10:.0f}%-{r['clamped_bbox_1000'][2] / 10:.0f}%]"
                for r in nudged_rows[:4]
                if isinstance(r, dict) and isinstance(r.get("clamped_bbox_1000"), list) and len(r["clamped_bbox_1000"]) == 4
            ]
            if coords:
                nudged_desc = f" Clamped safe hero zones: {'; '.join(coords)}."
        aperture_line = f"{aperture_line}CRITICAL APERTURE CLIPPING GUARD: {clip_warn}{nudged_desc}\n"
    eff_custom_text = (custom_text or "").strip() or ("__ACTIVE__" if plan.get("has_custom_text") else "")
    eff_eyelet = (
        bool(include_hanging_eyelet)
        if include_hanging_eyelet is not None
        else (
            bool(plan.get("include_hanging_eyelet"))
            if "include_hanging_eyelet" in plan
            else (eff_mode == "diecut_ornament")
        )
    )
    no_text_eyelet_block = _build_zero_text_and_eyelet_block(
        eff_mode, eff_custom_text or None, eff_eyelet, for_planner=False
    )
    extra_forbidden_lines: List[str] = []
    if eff_custom_text or is_diecut:
        extra_forbidden_lines.append(
            "- ZERO embedded text, letters, numbers, slogans, banners, ribbons, scrolls, logos, or typography anywhere.\n"
        )
    if eff_eyelet:
        extra_forbidden_lines.append(
            "- ZERO painted hanging holes, eyelet loops, top rings, ornament tabs, strings, or keyrings.\n"
        )
    extra_forbidden = "".join(extra_forbidden_lines)
    if (not is_diecut) and len(z_planes) >= 4:
        bg_sw = ", ".join(f"{p['swatch_name']} (z={p['z_idx']})" for p in z_planes[:2])
        fg_sw = ", ".join(f"{p['swatch_name']} (z={p['z_idx']})" for p in z_planes[2:])
        depth_band_line = (
            "- ONE CONTIGUOUS DEPTH BAND PER SWATCH (NO BACKGROUND/FOREGROUND OVERLOADING): Each swatch owns "
            f"strictly ONE depth band! Paint distant sky, sunburst rays, and upper sky clouds EXCLUSIVELY in "
            f"background swatches ({bg_sw})—NEVER paint foreground accent or earth/cliff swatches ({fg_sw}) "
            "across distant sky rays, upper sky clouds, or background beams (overloading causes severe depth inversions!).\n"
        )
    else:
        depth_band_line = ""
    if is_diecut:
        topo_line = (
            "Keep the base silhouette one cohesive connected shape centered on pure white (#FFFFFF); "
            "discrete flat-glued decorative cardstock accents are allowed strictly inside the silhouette where planned."
            if plan.get("allow_multipiece_applique")
            else (
                "Every colored cardstock layer MUST stay contained inside ONE cohesive, connected central silhouette "
                "(zero detached floating pieces and DO NOT extend shapes to the outer image borders)."
            )
        )
    else:
        topo_line = (
            "Discrete flat-glued decorative cardstock accents are allowed where planned."
            if plan.get("allow_multipiece_applique")
            else (
                "Every foreground color mass must connect cleanly to the outer edges or ground; "
                "small bright accents (stars, glowing windows) must appear as crisp shapes on deeper planes."
            )
        )
    diecut_single_piece_line = (
        "- SINGLE-PIECE COHESIVE PLANES & APERTURE LAYERING (STRICT): Because allow_multipiece_applique=false "
        "on this die-cut craft, EVERY non-base swatch MUST form ONE single physically connected shape! Favor "
        "continuous silhouette layering + crisp >= 3.0 mm aperture cutouts revealing solid underlying color sheets "
        "(e.g. curling wave foam cutouts in a deep navy wave revealing bright sunset/crest cardstock underneath so "
        "waves stay boldly 2-tone!) rather than disconnected tiny matching-color dots on opposite sides of the piece. "
        "On twin-turret castles, keep open #FFFFFF sky between the twin turrets cleanly open (clouds hug the outer "
        "turret flanks without bridging across the top center gap), punch crisp 4-point or 5-point >= 4.0 mm geometric "
        "star cutouts cleanly through the clouds to z=0, align silhouette edges cleanly with zero uneven backing peeks, "
        "render all sunlit turret masonry in the warm gold/coral turret swatch (NEVER pale cream #F6F1E3 on battlements), "
        "and keep lower brick ramparts <= 45% height so sunlit turrets remain > 70% unoccluded!\n"
        if (is_diecut and not plan.get("allow_multipiece_applique"))
        else ""
    )
    compact_ornament_line = (
        "- COMPACT ORNAMENT PHYSICAL CUTTABILITY (<= 120 mm): Render bold, simplified graphic shapes with chunky "
        ">= 3.5 mm stained-glass / feather / floral panels and sturdy >= 2.5 mm paper bridges—STRICTLY ZERO thin dark "
        "hairline leading grids, fine webs, or micro-dots!\n"
        if is_compact_ornament
        else ""
    )
    plan_pens = plan.get("pen_accents") or []
    if plan_pens:
        pen_targets = ", ".join(
            str(p.get("target") or "").strip()
            for p in plan_pens
            if isinstance(p, dict) and str(p.get("target") or "").strip()
        )
        pen_guidance = (
            f"OPT-IN JOY PEN ACCENTS: Crisp thin dark (~0.4 mm) interior ink lines are allowed ONLY for: "
            f"{pen_targets or 'planned fine line accents'} strictly inside solid host planes.\n"
        )
        pen_forbidden = ""
    else:
        pen_guidance = (
            "CUT-ONLY CARDSTOCK (ZERO PEN STROKES): Render strictly solid flat-color cardstock planes with "
            "ZERO thin dark stroke lines, outline contours, pen accents, rigging lines, or cross-hatching.\n"
        )
        pen_forbidden = (
            "- ZERO thin dark stroke lines, ink outlines, rigging hairlines, or cross-hatching "
            "(cut-only solid cardstock planes only).\n"
        )
    opening_line = (
        "Re-illustrate this subject as a FLAT, MATTE, UNSHADED, ISOLATED, CENTERED DIE-CUT SILHOUETTE ON A CLEAN "
        "SOLID PURE WHITE (#FFFFFF) BACKGROUND with generous (~10%) pure white margin around ALL 4 sides so the "
        "silhouette cuts cleanly as a standalone shaped craft, strictly constrained to the exact cardstock swatches "
        "listed below (plus pure white #FFFFFF background outside the silhouette).\n"
        if is_diecut
        else (
            "Re-illustrate this scene as a FLAT, MATTE, UNSHADED, FULL-BLEED, EDGE-TO-EDGE paper-cut artwork "
            "strictly constrained to the exact cardstock swatches listed below.\n"
        )
    )
    staging_rule = (
        "- Keep the entire exterior background 100% solid pure white (#FFFFFF) with a generous (~10%) pure white "
        "margin around ALL 4 sides—NEVER draw a rectangular background fill, full-bleed sky backdrop, or border "
        "frame behind the silhouette! Stage the entire subject as ONE cohesive, connected, centered die-cut craft.\n"
        if is_diecut
        else (
            "- NO SKY-SWATCH REUSE IN LOWER MIDGROUND & STEPPED TERRAIN DEPTH (DEPTH-INVERSION BAN): Keep back sky swatches "
            "(e.g., z=0/z=1 night/twilight sky) STRICTLY in the upper sky—NEVER paint lower-half midground trees, pine "
            "silhouettes, hills, or ground shadows using the back sky swatch color! Paint lower-half trees/hills exclusively "
            "in their own higher-z_idx landscape swatches. On canyon/mesa/valley scenes, step distant horizon ridges -> "
            "midground mesas -> lower river valley floor -> foreground rim clearly back-to-front with stepped silhouette "
            "bands across >= 3 distinct terrain planes (NEVER collapse all mesas onto one flat terracotta slab, NEVER reveal "
            "sky z=0/z=1 inside a lower foreground river, and NEVER paint dark foreground earth/cliff swatches into top arch/oval corner spandrels!).\n"
        )
    )
    border_forbidden_line = (
        "- ZERO outer OR inner decorative borders, arch/oval/scalloped frame surrounds, picture frames, shadowboxes, "
        "tinted/colored background fills, or cropped silhouette edges touching the image boundary (keep ~10% pure "
        "white #FFFFFF margin around ALL 4 sides).\n"
        if is_diecut
        else (
            "- ZERO outer OR inner decorative borders, arch/oval/scalloped frame surrounds, picture frames, mats, or "
            "white margins (draw scene artwork edge-to-edge full bleed; outer frame bezels are added separately by MatFrame).\n"
        )
    )
    window_architectural_rule = (
        "- CONTOUR-RELIEF CRAFT-FAIR STEPPING, SYMMETRY & SILHOUETTE ARTICULATION (ACTIVE): Render crisp flat-swatch "
        "topographic contour bands (3-4 distinct visible stepped terraces per landform/snowbank/river/aurora curtain with "
        "zero soft gradients or painterly airbrushing!). For winter snowbanks & roof eaves, paint crisp stepped contours in "
        "cool/neutral winter whites & ice-blues (#FFFFFF, #F6F1E3, #CDE4F2, #86BEE0 — ZERO pink/peach tints!). For rivers & "
        "streams, paint braided S-curve contour reflection bands reflecting the aurora/moonlight. For cabins, cathedrals & "
        "lanterns, frame glowing `z=0` windows with crisp dark >= 1.8 mm mullions, unbroken snow-laden roof eaves (NEVER patchy "
        "dots on the roof!), and porch depth, and ALWAYS paint chimney smoke/steam in a pale cool/neutral winter swatch "
        "(#CDE4F2 Ice Blue, #F6F1E3 Warm Ivory, or #FFFFFF Pure White — NEVER cut chimney smoke from the dark brown cabin swatch!); "
        "for Gothic rose-windows / mandalas, render exact 8-fold radial $D_8$ stone tracery spokes & stained-glass petals "
        "100% unclipped inside the arch opening (and cleanly above y=68% when a bottom greeting plaque is planned!). For "
        "wildlife heroes (noble stag/deer), stage the head and proud 6-8 point antlers clearly against bright aurora or "
        "moonlit sky (NEVER over dark pine trees!) with bold >= 2.0 mm antler tines and >= 2.8 mm open gaps between tines.\n"
        if eff_style == "contour_relief"
        else (
            "- BOLD SINGLE-PANE ARCHITECTURAL WINDOWS & VEHICLE CAB PROFILES (CRITICAL): Mandate BOLD SINGLE-PANE "
            "(STRICTLY ZERO thin < 1.5 mm cross-mullion grids dividing cottage/cabin/lighthouse windows into 4-6 "
            "micro-panes!) glowing >= 4.0 mm architectural windows, lighthouse lantern openings, cottage/cabin windows, "
            "castle arches, and locomotive cab openings separated by sturdy >= 2.5 mm solid piers so windows NEVER "
            "shrink below cuttable width even after 0.88 arch safe-insetting! Strictly FORBID tiny < 2.5 mm window dots, "
            "10-15-pane grids, long rows of miniature train passenger-car windows, or thin balcony pickets!\n"
        )
    )
    return (
        f"{opening_line}"
        f"Story essence: {plan.get('story_essence', '')}\n"
        f"Mood: {plan.get('mood', '')} | Adaptation latitude: {lat} | Style: {eff_style}\n"
        f"Focal heroes: {', '.join(plan.get('focal_subjects', []))}\n"
        f"Composition moves: {moves}\n"
        f"{aperture_line}"
        f"EXACT ALLOWED SWATCHES (back-to-front):\n{planes_desc}\n"
        f"{topo_line}\n"
        f"{pen_guidance}"
        f"{notes_line}"
        "SOLID PAPER-CUT & CARDSTOCK-FIDELITY RULES (CRITICAL):\n"
        f"{no_text_eyelet_block}"
        f"{depth_band_line}"
        "- NO INNER DECORATIVE FRAMES (CRITICAL): NEVER paint ANY inner decorative frame, stepped/ornate gold or cream "
        "Art Deco border, concentric arch/oval ring, scalloped border, or vignette surround inside the artwork! When a "
        "physical frame is active, the physical 3-layer MatFrame IS the frame—drawing an inner stepped/ornate border "
        "creates a redundant double frame AND steals multipiece applique slots from focal details like peacock eye-feathers!\n"
        "- DISTINCT SWATCHES FOR OVERLAPPING FOREGROUND SILHOUETTES & TREE DEPTH ORDER (CRITICAL): "
        "NEVER paint a foreground subject's roof, spire, turret crown, or finial (spires, turrets, roofs, crowns) in "
        "the exact same swatch as adjacent sky clouds directly behind it (e.g., NEVER merge dark navy castle spires "
        "into dark navy starry clouds—use a distinct contrasting foreground swatch!). AND NEVER paint foreground "
        "framing trees/pines overlapping in front of a mid-ground bridge, viaduct, or foreground cliff using a deeper "
        "midground slope swatch (z behind the bridge/cliff)—foreground framing trees MUST belong to the highest "
        "foreground z_idx swatch, or else stay strictly behind the bridge/cliff on the distant slope!\n"
        f"{window_architectural_rule}"
        "- HERO-OVER-FOLIAGE Z-ORDER (CRITICAL): Primary focal accents and heroes (e.g., bright hibiscus/flower "
        "blooms, focal animals, boats, trains) MUST sit cleanly IN FRONT OF (higher z_idx than) surrounding "
        "background/midground foliage, leaves, and landscapes so foreground leaves NEVER overlap or shadow-clip the "
        "hero blooms or focal subjects!\n"
        f"{diecut_single_piece_line}"
        f"{compact_ornament_line}"
        "- GALLERY-GRADE CRAFT ARTICULATION — MANDATORY TWO-TONE HERO DETAIL & ANTI-MICRO-LACE (CRITICAL): Design this "
        "like a museum-grade hand-cut paper shadowbox, NEVER undifferentiated flat monochrome slabs and NEVER a fragile "
        "lacy poster! Every primary focal hero MUST have bold, purposeful, cuttable layered contrast articulation "
        "(>= 3.5 mm contrasting layered applique patches OR >= 3.5 mm solid-walled negative cutouts directly on the hero "
        "silhouette): (a) calico/two-tone koi MUST display bold >= 3.5 mm contrasting calico dorsal patches/markings on "
        "each koi body + sculpted flared fins/tails (NEVER two flat monochrome koi slabs!); (b) Art Deco peacock fans "
        "MUST display bold SOLID gold teardrop medallions (>= 4.0 mm wide solid teardrops, STRICTLY ZERO ultra-thin "
        "< 1.0 mm hollow wire rings!) across the emerald fan plus bold >= 3.5 mm layered wing/chest/crest contrast on "
        "the peacock body; (c) vintage steam locomotives MUST display a crisp smokestack, bold >= 4.0 mm single-pane "
        "glowing cab window, contrasting boiler dome/headlamp/cowcatcher accents, and bold >= 3.5 mm solid-rimmed "
        "wheel cutouts (NEVER a flat dark train slab!); (d) lighthouses, cottages, cabins, castles, and camper vans "
        "MUST feature bold >= 4.0 mm single-pane glowing windows/arches/doorways + stepped crag/turret/roof contrast; "
        "(e) howling wolves/crags/pines MUST separate crisp wolf anatomy cleanly above stepped rocky ledges with crisp "
        "pine branches, and stained-glass owls MUST show chunky >= 3.5 mm symmetrical colored panels inside sturdy "
        ">= 2.5 mm ribs; (f) flowers use overlapping petal tiers + contrasting centers, and moons are distinct circular "
        "or crescent discs isolated inside darker sky (NEVER a flat uniform yellow sky wash!). SIMULTANEOUSLY enforce "
        "a bold drag-blade minimum feature scale (>= 2.5-3.0 mm solid ribs/bridges, >= 3.5 mm cutouts, MAX 4-6 bold "
        "graphic segments per patterned hero)—STRICTLY ZERO fine hatching, tiny polka-dots, thin cross-mullion window "
        "grids, hollow < 1.0 mm wire rings, delicate lacy filigree chevrons, barstools, bowls/chopsticks, speckled "
        "puddle splatters, tiny balcony railings, 10 tiny strung bead lanterns, or wispy amorphous steam clouds!\n"
        "- ENCLOSING RIM RULE FOR PATTERNED HEROES (CRITICAL): EVERY patterned standalone hero—BOTH primary and "
        "secondary (e.g., BOTH large and small hot-air balloons, lanterns, patterned sails)—MUST enclose ALL interior "
        "stripes, chevrons, wavy bands, windows, or cutouts (INCLUDING 100% of the curved top dome cap!) inside a CONTINUOUS "
        ">= 2.8 mm solid outer outline border of the hero's own primary dark Espresso Brown cardstock color—interior gold/ivory "
        "stripes/bands must NEVER open out the top dome or run edge-to-edge to slice ANY balloon crown flat or side in half! "
        "For patterned hot-air balloons, give BOTH primary AND secondary balloons strictly 2-3 bold horizontal or chevron "
        "bands (>= 4.0 mm cutouts separated by >= 3.0 mm unbroken ribs inside an unbroken >= 2.8 mm solid outer dome+side rim, "
        "MAX 4-6 clean symmetrical cutouts total—NEVER reduce the secondary balloon to just two oval ghost eye-holes, NEVER "
        "leave it blank monochrome, NEVER chop the top dome flat, and NEVER draw thin < 1.5 mm criss-crossing diagonal lattice "
        "grids!), keep BOTH balloons cleanly inside the arch safe zone (x in [18%, 76%], y in [18%, 62%]) well clear of the "
        "curved arch border, keep the glowing sun + distant stepped horizon mesas strictly in Ochre Gold (z=1) cleanly distinct "
        "above Rust Terracotta (z=3) foreground canyon walls (NEVER turn the sun Rust Terracotta!), and keep ZERO dark blotches!\n"
        "- HERO CONTRAST & COMMUNICATIVE CARDSTOCK IDIOMS: Make the primary focal subject POP unmistakably against the background "
        "with crisp, iconic paper-cut storytelling details—even if boldly reimagined from the literal prompt! Examples:\n"
        "  * Ramen/street shop: ONE large clean rectangular glowing shoji window with bold >= 4 mm geometric grid mullions, ONE neat "
        "3-to-4-panel SPLIT noren curtain with clear >= 3 mm open vertical gaps between fabric panels in a crisp contrasting light swatch, "
        "3-4 large bold glowing lanterns, clean stepped pagoda/shop eaves, smooth sweeping curved street reflection bands (NEVER speckled "
        "splatters!), and a large bold foreground cat silhouette anchored cleanly to the bottom edge.\n"
        "  * Sailboat (and multi-panel heroes): At most 2 clean non-overlapping bold triangular sails "
        "(1 triangular jib + 1 triangular mainsail with a clean open sky gap between them—NEVER overlapping double "
        "foresails, split staysails, or stacked micro-sails that shred during peel hardening!) in a crisp light "
        "swatch (Warm Ivory/White) + strong contrasting dark wooden hull centered cleanly over bold layered ocean "
        "wave bands and sunset sky.\n"
        "  * Cabin/lighthouse/castle/architecture/vehicles: Crisp straight-edged roof/turret silhouettes and at most "
        "3-5 bold oversized >= 4.0 mm SINGLE-PANE geometric window/arch/cab cutouts with sturdy >= 2.5 mm piers and "
        "ZERO thin < 1.5 mm cross-mullion window grids (NEVER tiny < 2.5 mm dot rows, 15-pane lantern grids, or "
        "delicate railing slats, and never blank featureless blocks!). On two-tone camper vans & vehicles, keep a bold "
        ">= 2.5 mm light V-nose/bumper clean from dark front overhangs, keep side windows crisp bold navy (>= 2.5 mm wide, "
        "<= 14% of van area), keep >= 3.5 mm clear beach/sky gap separating the camper van from the curling ocean wave, "
        "NEVER paint the curling wave in the exact same Turquoise swatch as the camper van body (keep wave Deep Ocean + Ivory), "
        "paint any roof surfboard in a high-contrast LIGHT or TEAL swatch that pops against the sunset sky (NEVER the "
        "same terracotta/coral swatch as the sunset sky behind it!), and render crisp circular wheels anchored cleanly "
        "under the chassis; on curling ocean waves, carve bold >= 2.2 mm contrasting foam/crest curls so waves never "
        "collapse into a single solid color!\n"
        "  * Patterned/multi-tone heroes (calico koi, Art Deco peacock, steam locomotive, stained-glass owl): ALWAYS "
        "layer bold >= 3.5 mm contrasting cardstock patches/appliques or >= 3.5 mm solid-walled cutouts directly on the "
        "hero (e.g., bold orange/charcoal/ivory calico patches on koi; solid >= 4.0 mm gold teardrop medallions—NEVER "
        "hollow < 1.0 mm wire rings—on peacock fans; crisp smokestack, glowing cab window, and solid-rimmed wheels on "
        "locomotives)—NEVER flat undifferentiated monochrome hero slabs!\n"
        "  * Holiday & seasonal craft motifs (snowflakes, gift boxes, character figures, hearths): render 6-point snowflakes "
        "strictly >= 19 mm diameter (19-24 mm) with crisp narrow 2.2-2.6 mm pointed arms & >= 3.2 mm open V-notches in pure flat #FFFFFF or Honey Gold "
        "(ZERO light-blue/gray inner shading and ZERO chunky fused hexagon blobs!), strictly inside [22%, 76%] x [20%, 74%] "
        "clear of the oval bezel & green holly boughs (and strictly above y=68% on bottom-plaque bauble cards so zero snowflakes sit behind text plaques!); keep ALL "
        "hanging baubles & snowflakes well inside [22%, 78%] x [18%, 78%] clear of oval/arch spandrel corners; on "
        "night-sky cardinal cards keep deep #1B2A4A/#154360 night sky continuous behind the lower pine branches and use #F7E49C "
        "Buttercream ONLY for crisp small stars/moon (STRICTLY ZERO yellow snowdrifts or glowing lower hills behind branches!), "
        "give the cardinal a bold >= 3.5 mm #E5B44B Honey Gold beak, a >= 5.5 mm wide triangular dark (#4E2B18/#17191C) facial mask (at z=3 with branch) with a crisp >= 3.4 mm circular #FFFFFF eye patch/cutout (>= 9 mm^2!), and a bold layered stepped wing feather tier (`#A62E2A`/`#4E2B18` or `>= 2.4 mm` stepped notch—NOT a flat red slab!), "
        "keep corner holly/pine foliage strictly compact (<= 14% canvas area, NEVER behind baubles!) rendered as chunky >= 5.0 mm solid scalloped evergreen leaf-fan silhouettes, >= 4.5 mm serrated holly leaves, and >= 3.8 mm (`>= 11 mm^2`) red holly berries (STRICTLY ZERO thin < 2.5 mm needle comb teeth or fern feathers!), "
        "and render ONLY 3 crisp circular gold baubles (NEVER 4!) >= 22 mm diameter cleanly in open Midnight Navy sky inside [22%, 72%] x [24%, 74%] (>= 4.0 mm clear of foliage & oval bezel!), each with ONE large >= 7.5 mm (>= 38 mm^2) central 4-point star cutout inside a >= 3.6 mm solid circular gold ring suspended on straight >= 2.4 mm vertical gold straps (ZERO thin pear necks or oval bezel clipping!); "
        "on bottom-plaque bauble cards use #183626 Deep Pine at z=0, keep z=1 Crimson baubles/ribbons/bows 100% SOLID (ZERO interior cutout holes or gold bows!), place #E5B44B Honey Gold at z=2 for 3 bold >= 18 mm 6-point golden snowflakes (crisp 2.2-2.6 mm pointed arms & deep >= 3.2 mm V-notches!) + solid gold bauble caps & stars, place Warm Ivory #F6F1E3 at z=3 for symmetrical bold medallions, and place Sage Leaf #8FAE8B strictly at TOP z=4 rendered ONLY above y=40% as broad >= 5.0 mm solid scalloped bough silhouettes & >= 4.5 mm serrated holly leaves + red berries ABOVE the ribbons (STRICTLY ZERO individual pine needle teeth, needle slits, comb lines, bottom corner sprigs below y=45%, and NEVER place Sage Leaf behind baubles at z=1!), "
        "make hanging bauble ribbons sturdy 2.5-3.8 mm vertical bands well inside the frame aperture with >= 3.0 mm clear separation between the 3 baubles & 2-loop open-notch bows, tuck bow tails neatly horizontally ABOVE the bauble shoulders (never vertical bridge struts!), "
        "keep Warm Ivory (#F6F1E3) and Honey Gold (#E5B44B) bauble medallions bold >= 3.0 mm symmetrical geometric stars/bands across ALL 3 baubles (MAX 10-12 bold elements total—STRICTLY ZERO tiny 1-mm polka dots or < 1.4 mm slits!), and keep ZERO tiny < 16 mm white snowflakes above MERRY (use 2-3 bold >= 18 mm Honey Gold snowflakes in open upper sky!), "
        "give left, center, and right baubles clean rounded/pointed bottom finials strictly above y=71% with >= 4.0 mm Deep Pine clearance above the plaque, and NEVER paint a hanging bauble in the exact same Forest Green swatch as the overarching boughs above it! "
        "On Nutcracker & tree cards, keep Midnight Navy #1B2A4A starry sky at z=0 (NEVER hide Marigold Gold at z=0, STRICTLY ZERO teal background forest trees, ZERO white snow ground sheet at bottom, and STRICTLY ZERO white snowflakes anywhere!), keep christmas_tree at z=1 as ONE cohesive FOAM_TAPE piece (STRICTLY ZERO disconnected corner green poinsettia leaves on z=1 so L1 stays FOAM_TAPE for strong 2.5D shadow depth!), put Espresso Brown hat/belt/boots at z=2, Coral Peach face/jaw/hands at z=3, Crimson tunic/poinsettias/red baubles/gift ribbons at z=4, Warm Ivory beard/mustache/hair/pants/gift boxes at z=5 (AFTER Crimson & Espresso so beard sits atop coat and gifts never invert!), Honey Gold at z=6, place the Christmas tree lower so its bold >= 12 mm 5-point #F2A922 gold topper star sits strictly below y=17% well clear of the top arch bezel (never clipped by the frame!), end christmas_tree bottom boughs cleanly at y=74% (trunk base y=74%..78%), place ONLY 2 rectangular wrapped gifts (left_gift >= 4.5 mm clear above left_poinsettia + center_gift [76%, 44%, 91%, 62%] over open Navy sky >= 3.5 mm clear of tree trunk & poinsettias!) as solid Warm Ivory boxes with bold >= 2.5 mm Crimson cross-ribbons & solid Gold bow (ZERO hole inside bow!), put ONLY 3 bold >= 8.0 mm Crimson baubles + 3 bold >= 8.0 mm Honey Gold baubles on the tree (total <= 10 pieces per layer, NO thin bauble stems!), give Nutcracker 2 bold >= 2.6 mm diagonal X gold chest straps (NO thin horizontal lines!), render ONLY left_poinsettia and right_poinsettia (ZERO stray red petals in bottom center!) strictly as 5-6 LARGE BOLD SEPARATED DIAMOND RED PETALS (>= 6.0 mm wide, radiating from ONE >= 4.5 mm solid Marigold hexagon center with crisp >= 2.2 mm open Navy gaps between petals!), include Soft/Coral Peach (#F5C9B0/#EE9B82) specifically for Nutcracker face, solid chin/jaw & hands, keep >= 4.0 mm open Navy gap between Nutcracker's left arm/staff and the tree, give the tree >= 4.0 mm stepped bough notches, give Nutcracker crisp >= 2.4 mm dark open eyes + solid jaw above white beard (NO tiny tooth grid hole!), and keep full dark Espresso Brown #4E2B18 boots cleanly visible above y=94%! "
        "On fireplace & stocking cards, make the horizontal mantel beam 100% SOLID smooth Espresso Brown #4E2B18 (ZERO grey brick notches!), render the Pewter stone chimney/surround & hearth base (extended 100% flush down to y=100% bottom edge, ZERO dark blue gap!) with ONLY 4-6 oversized clean geometric stone blocks (>= 18x9 mm with straight >= 3.0 mm mortar bars—STRICTLY ZERO small wavy mortar lines or radial arch keystone grids!), leave the open #1B2A4A Midnight Navy wall above the candles 100% open and clear (STRICTLY ZERO unrequested wall wreath, mirror, or clock!), "
        "paint the recessed firebox back wall in exact #1B2A4A Midnight Navy framed by a bold >= 4.5 mm solid Espresso Brown firebox arch surround + 2 crisp diagonal crossed firewood logs + bright #F2A922 hearth flame, "
        "keep ALL 4 Warm Ivory pillar candles (>= 4.5 mm wide, >= 13 mm tall, crisp straight vertical edges) standing 100% clear in open Navy ABOVE the horizontal garland (y=28%..34%, ZERO holly/pine leaves rising above y=27% into candle sides!) and flat horizontal candle tops with BOLD >= 3.5x5.5 mm golden flames sitting atop the flat candle rim (ZERO flame carved down inside white candle body!), keep ONLY ONE 100% SOLID 2-loop crimson bow at the center of the mantel garland (ZERO dark slit holes inside the bow loops, and ZERO red blobs on far left/right!), "
        "and hang ALL 3 distinct-color stockings cleanly ABOVE the Espresso firebox arch (>= 3.0 mm Pewter gap) with TALL >= 4.5 mm Warm Ivory cuffs on ALL 3 stockings (NEVER a red cuff on the right white stocking!) AND >= 2.4 mm wide Warm Ivory hanging loops attached cleanly to ALL 3 cuffs (left Crimson, center Forest Green #1D7344, right Warm Ivory with bold >= 12 mm^2 / >= 2.8 mm wide Crimson heel & toe) and ZERO unrequested pets/cats! "
        "Keep castle-in-clouds cake toppers free of unrequested green grass hills, and punch every hearth fire, candle flame, glowing window, and star cleanly through to the luminous z=0 backing swatch!\n"
        "- Paint each focal hero silhouette cleanly in its assigned foreground swatch(es)—NEVER paint a shaded side or dark "
        "roof using the background sky color, and NEVER paint a bright color (like cream/white) unless it is one of the exact "
        "listed swatches above!\n"
        f"{staging_rule}"
        "- Punch ONLY crisp glowing windows, lantern glass, moon, stars, or light beams in the z=0 backing swatch "
        "(NEVER paint exterior castle turret roofs, spires, flags/pennants, or outer building walls in the z=0 cream/ivory swatch—use a rich dark foreground swatch for roofs/spires!).\n"
        "ABSOLUTE FORBIDDEN ARTIFACTS:\n"
        f"{pen_forbidden}"
        f"{extra_forbidden}"
        "- ZERO painterly light/shadow shading on a hero object that uses background sky/water color to split a solid "
        "silhouette (use intentional bold >= 3.5 mm layered contrasting cardstock patches/appliques or solid-walled cutouts instead).\n"
        "- ZERO painted drop shadows, cast shadows, bevels, or 3D embossing.\n"
        "- ZERO gradients, soft airbrushing, glows, or painterly brush textures.\n"
        f"{border_forbidden_line}"
        "- ZERO floating 0.3 mm strings, hairline whiskers, lacy confetti, speckles, or halftone dots.\n"
        "- ZERO tiny < 2.5 mm window dots, thin cross-mullion window grids, hollow < 1.0 mm wire rings, 15-pane "
        "shoji/lantern grids, long rows of miniature train-car windows, or inner stepped/ornate gold/cream decorative "
        "borders inside framed scenes.\n"
        "- ZERO unrequested animals, sleeping cats, dogs, people, or decorative props that were NOT explicitly asked for in the prompt.\n"
        "- Use ONLY flat solid regions of the listed hex swatches with razor-sharp vector-like silhouettes."
    )


def realize_adapted_artwork(
    img_rgb: Optional[np.ndarray],
    plan: Dict[str, Any],
    *,
    w_mm: float,
    h_mm: float,
    mode: Optional[str] = None,
    frame_shape: Optional[str] = None,
    frame_border_mm: float = 0.0,
    custom_text: Optional[str] = None,
    include_hanging_eyelet: Optional[bool] = None,
    palette_locked: Optional[bool] = None,
    palette_finishes: Optional[Dict[str, str]] = None,
    style_profile: Optional[str] = None,
    api_key: Optional[str] = None,
    iterative_notes: str = "",
    region_callout_rgb: Optional[np.ndarray] = None,
    region_annotations: Optional[Sequence[Dict[str, Any]]] = None,
    timeout: float = 60.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Render a flat, matte, swatch-locked artwork via Gemini Image (or deterministic fallback)."""
    z_planes = plan.get("z_planes") or []
    if not z_planes:
        raise ValueError("AdaptationPlan must contain at least one z_plane.")
    eff_mode = str(mode or plan.get("mode") or "shadowbox_framed").strip()
    eff_style = str(style_profile or plan.get("style_profile") or "classic").strip().lower()
    if eff_style not in VALID_STYLE_PROFILES:
        eff_style = "classic"
    aspect_ratio = pick_gemini_aspect_ratio(w_mm, h_mm)
    eff_locked = bool(plan.get("palette_locked")) if palette_locked is None else bool(palette_locked)
    if eff_locked:
        locked_str = ", ".join(f"{p['swatch_name']} ({p['swatch_hex']})" for p in z_planes)
        lock_note = f"STRICT PALETTE LOCK: Render ONLY using exact hexes [{locked_str}]. ZERO unowned colors."
        iterative_notes = f"{iterative_notes} | {lock_note}" if (iterative_notes or "").strip() else lock_note

    if not api_key or not str(api_key).strip():
        return _fallback_realize(img_rgb, plan, w_mm=w_mm, h_mm=h_mm, mode=eff_mode)

    clean_key = _validate_api_key(api_key)
    prompt_text = _build_reillustrator_prompt(
        plan,
        iterative_notes,
        mode=eff_mode,
        w_mm=w_mm,
        h_mm=h_mm,
        frame_shape=frame_shape,
        frame_border_mm=frame_border_mm,
        custom_text=custom_text,
        include_hanging_eyelet=include_hanging_eyelet,
        style_profile=eff_style,
    )
    if region_annotations:
        reg_clause = format_region_annotations_prompt(region_annotations)
        if reg_clause:
            prompt_text = (
                f"{prompt_text}\n\n"
                "VISUAL REGION CALLOUT GUIDE: The second reference image highlights numbered target region(s) (#1..#N). "
                f"{reg_clause}"
            )

    parts: List[Dict[str, Any]] = [{"text": prompt_text}]
    if img_rgb is not None and img_rgb.ndim == 3 and img_rgb.shape[2] >= 3:
        parts.append({
            "inlineData": {
                "mimeType": "image/jpeg",
                "data": _encode_rgb_jpeg_b64(img_rgb[:, :, :3]),
            }
        })
    if region_callout_rgb is not None and region_callout_rgb.ndim == 3 and region_callout_rgb.shape[2] >= 3:
        parts.append({
            "inlineData": {
                "mimeType": "image/jpeg",
                "data": _encode_rgb_jpeg_b64(region_callout_rgb[:, :, :3]),
            }
        })

    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {
            "responseModalities": ["IMAGE"],
            "imageConfig": {"aspectRatio": aspect_ratio},
        },
    }
    headers = {"x-goog-api-key": clean_key, "Content-Type": "application/json"}
    cache_key = hashlib.sha256(clean_key.encode("utf-8")).hexdigest()[:16]
    memo_img_model = _DIRECTOR_IMG_MODEL_CACHE.get(cache_key)
    img_candidates = (
        [memo_img_model] + [m for m in CANDIDATE_IMAGE_MODELS if m != memo_img_model]
        if memo_img_model
        else list(CANDIDATE_IMAGE_MODELS)
    )
    winning_image_model = img_candidates[0]
    data: Optional[Dict[str, Any]] = None
    last_status: Optional[int] = None
    try:
        with httpx.Client(timeout=timeout) as client:
            for model_name in img_candidates:
                endpoint = (
                    f"https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{model_name}:generateContent"
                )
                resp = client.post(endpoint, json=payload, headers=headers)
                if resp.status_code == 200:
                    data = resp.json()
                    winning_image_model = model_name
                    _DIRECTOR_IMG_MODEL_CACHE[cache_key] = model_name
                    break
                last_status = resp.status_code
                if resp.status_code in (400, 404):
                    continue
                raise UpstreamProviderError(f"Gemini Image returned HTTP {resp.status_code}.") from None
    except UpstreamProviderError:
        raise
    except httpx.HTTPStatusError as exc:
        raise UpstreamProviderError(f"Gemini Image returned HTTP {exc.response.status_code}.") from None
    except (httpx.HTTPError, ValueError):
        raise UpstreamProviderError("Gemini Image request failed due to network or transport error.") from None
    if data is None:
        raise UpstreamProviderError(f"Gemini Image returned HTTP {last_status or 404}.") from None

    decoded_rgb: Optional[np.ndarray] = None
    finish_reasons: List[str] = []
    if isinstance(data, dict):
        for cand in data.get("candidates", []) or []:
            if not isinstance(cand, dict):
                continue
            fr = cand.get("finishReason")
            if fr:
                finish_reasons.append(str(fr))
            content = cand.get("content")
            for part in (content or {}).get("parts", []) or []:
                if not isinstance(part, dict):
                    continue
                inline = part.get("inlineData") or part.get("inline_data")
                if isinstance(inline, dict) and inline.get("data"):
                    try:
                        raw_bytes = base64.b64decode(inline["data"], validate=True)
                        with Image.open(io.BytesIO(raw_bytes)) as im:
                            if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
                                rgba = im.convert("RGBA")
                                bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                                decoded_rgb = np.asarray(Image.alpha_composite(bg, rgba).convert("RGB"), dtype=np.uint8)
                            else:
                                decoded_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
                        break
                    except Exception:
                        raise UpstreamProviderError("Gemini Image returned unreadable image bytes.") from None
            if decoded_rgb is not None:
                break

    if decoded_rgb is None:
        detail = f" (finishReason={finish_reasons[0]})" if finish_reasons else ""
        raise UpstreamProviderError(f"Gemini Image response did not contain an image payload{detail}.")

    fitted = _cover_crop_to_aspect(decoded_rgb, w_mm, h_mm, max_side=1024)
    if eff_locked:
        pal_rgb_q = np.array([_hex_to_rgb(p["swatch_hex"]) for p in z_planes], dtype=np.uint8)
        pal_lab_q = np.stack([_hex_to_lab(p["swatch_hex"]) for p in z_planes], axis=0)
        lab_q = rgb_to_true_lab(fitted).reshape(-1, 3).astype(np.float32)
        lbl_q = np.argmin(np.linalg.norm(lab_q[:, None, :] - pal_lab_q[None, :, :], axis=2), axis=1)
        quant = pal_rgb_q[lbl_q].reshape(fitted.shape)
        if eff_mode in ("diecut_ornament", "diecut_cake_topper"):
            lab_f = rgb_to_true_lab(fitted).astype(np.float32)
            near_w = (lab_f[:, :, 0] >= 95.0) & (np.hypot(lab_f[:, :, 1], lab_f[:, :, 2]) <= 6.0)
            if near_w.any():
                _, lbls_bg = cv2.connectedComponents(near_w.astype(np.uint8), connectivity=4)
                b_lbls = set(np.unique(lbls_bg[0, :]).tolist()) | set(np.unique(lbls_bg[-1, :]).tolist()) | set(np.unique(lbls_bg[:, 0]).tolist()) | set(np.unique(lbls_bg[:, -1]).tolist())
                b_lbls.discard(0)
                if b_lbls:
                    bg_m = np.isin(lbls_bg, list(b_lbls))
                    quant = quant.copy()
                    quant[bg_m] = (255, 255, 255)
        fitted = np.ascontiguousarray(quant, dtype=np.uint8)
    meta = _measure_swatch_purity(fitted, z_planes)
    meta.update({
        "aspect_ratio_requested": aspect_ratio,
        "output_shape": [int(fitted.shape[0]), int(fitted.shape[1]), 3],
        "engine_used": winning_image_model,
    })
    return fitted, meta
