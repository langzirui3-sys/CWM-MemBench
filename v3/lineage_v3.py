"""Canonical world identity, 4-level anti-leakage rules, and output isolation for MemBench v3."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

# Hard-protected paths that MemBench v3 must NEVER write to or overwrite.
PROTECTED_PATH_PARTS = frozenset(
    {
        "cwm_membench_v1",
        "cwm_membench_v2",
        "icml_paper_main_table",
        "icml_final_blitz",
        "solar_qsa_cache",
        "solar_qsa_v2",
    }
)
PROTECTED_PREFIXES = ("icml_deep_sidechannel_qsa",)

# Level 1 Blocklist: Exact 24 QSA train/val worlds from UNSEEN_LINEAGE_CHECK.json
# (sha256: 52aadabe6089486acfde15367be0de7663f586bed8d057214eeaf520530426fd).
QSA_TRAIN_ART_KUBRIC_IDS = frozenset(
    {
        "0001",
        "0002",
        "0003",
        "0004",
        "0005",
        "0006",
        "0007",
        "0008",
        "0009",
        "0010",
        "0011",
        "0012",
        "0014",
    }
)

QSA_TRAIN_WORLDS = frozenset(
    {*(f"art_kubric/{sid}" for sid in QSA_TRAIN_ART_KUBRIC_IDS)}
    | {
        "tartan/abandonedfactory",
        "tartan/amusementpark",
        "tartan/ancienttowns",
        "tartan/cyberpunkdowntown",
        "tartan/gascola",
        "tartan/hospital",
        "vkitti2/scene02",
        "vkitti2/scene06",
        "vkitti2/scene20",
    }
)

QSA_VAL_WORLDS = frozenset(
    {
        "tartan/office",
        "vkitti2/scene18",
    }
)

QSA_BLOCKED_WORLDS = QSA_TRAIN_WORLDS | QSA_VAL_WORLDS

# Level 2 Blocklist: Legacy v1/v2 development & high-frequency tuning scenes.
# Permanently restricted to the `dev` split; never eligible for `test_ready`.
LEGACY_DEV_WORLDS = frozenset(
    {
        "tartan/office",
        "opencwm/static_04",
        "opencwm/rigid_01",
        "opencwm/state_01",
    }
)

# Explicitly verified unseen candidate pools registered for MemBench v3.
UNSEEN_VKITTI2_WORLDS = frozenset({"vkitti2/scene01"})
UNSEEN_FANCY20_WORLDS = frozenset({f"fancy20/a{i}" for i in range(11, 21)})

# Canonical dataset alias normalization.
_DATASET_ALIASES = {
    "tartanair": "tartan",
    "tartanair1": "tartan",
    "tartanair2": "tartan",
    "tartanair_v1": "tartan",
    "tartanair_v2": "tartan",
    "tartanground": "tartan",
    "tartan": "tartan",
    "art-kubric": "art_kubric",
    "art_kubric": "art_kubric",
    "artkubric": "art_kubric",
    "vkitti": "vkitti2",
    "vkitti2": "vkitti2",
    "scannet++": "scannetpp",
    "scannetpp": "scannetpp",
    "dl3dv": "dl3dv10k",
    "dl3dv-10k": "dl3dv10k",
    "dl3dv10k": "dl3dv10k",
    "open-cwm": "opencwm",
    "open_cwm": "opencwm",
    "opencwm": "opencwm",
    "canary_v2": "opencwm",
    "matrix-game": "matrix_game",
    "matrix_game": "matrix_game",
    "blender": "blender",
    "fusepoint": "fusepoint",
    "fancy20": "fancy20",
    "yahaha": "yahaha",
}

# Known cross-dataset / alias world equivalences (e.g., Plaza == state_01, office2 == office).
_SCENE_ALIASES = {
    "office2": "office",
    "office_01": "office",
    "office_02": "office",
    "office_03": "office",
    "tartan_office_01": "office",
    "tartan_office_02": "office",
    "tartan_office_03": "office",
    "atrium": "office",
    "abandonedfactory_night": "abandonedfactory",
    "abandonedfactorynight": "abandonedfactory",
    "amusement": "amusementpark",
    "plaza": "state_01",
    "state01": "state_01",
    "rigid01": "rigid_01",
    "static04": "static_04",
}

# 6-track target independent source-scene quotas for MemBench v3.
TRACK_DEFINITIONS = {
    1: {
        "name": "Long-Horizon Static Revisit",
        "target_independent_worlds": 30,
        "target_episodes": 45,
        "primary_metric": "gt_roi_lpips",
        "direction": "lower_is_better",
    },
    2: {
        "name": "Dynamic Rigid & Anti-Ghosting",
        "target_independent_worlds": 25,
        "target_episodes": 40,
        "primary_metric": "mor_lpips",
        "direction": "lower_is_better",
    },
    3: {
        "name": "Off-Screen State Edit",
        "target_independent_worlds": 20,
        "target_episodes": 35,
        "primary_metric": "sar_ap",
        "direction": "higher_is_better",
    },
    4: {
        "name": "Memory Stress & Aliasing",
        "target_independent_worlds": 20,
        "target_episodes": 40,
        "primary_metric": "degraded_roi_lpips",
        "direction": "lower_is_better",
    },
    5: {
        "name": "Stationary Stability & Exposure",
        "target_independent_worlds": 15,
        "target_episodes": 30,
        "primary_metric": "structural_canny_px",
        "direction": "lower_is_better",
    },
    6: {
        "name": "Real-World Zero-Shot Memory",
        "target_independent_worlds": 30,
        "target_episodes": 40,
        "primary_metric": "gt_roi_lpips",
        "direction": "lower_is_better",
    },
}


def assert_safe_output_path(path: Path | str) -> Path:
    """Reject any write targeting protected v1/v2/ICML/QSA directories."""
    resolved = Path(path).resolve()
    for part in resolved.parts:
        if part in PROTECTED_PATH_PARTS or any(part.startswith(p) for p in PROTECTED_PREFIXES):
            raise ValueError(f"Refusing write to protected path: {resolved} (matched '{part}')")
    return resolved


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_scene_token(raw: str) -> str:
    """Normalize a scene identifier while preserving meaningful underscores/digits."""
    s = raw.strip().lower()
    s = re.sub(r"[^a-z0-9_]+", "_", s).strip("_")
    # Strip trailing degradation or weather suffixes for canonical world dedup.
    s = re.sub(r"_(degraded_geo|degraded|clean)$", "", s)
    if s in _SCENE_ALIASES:
        return _SCENE_ALIASES[s]
    compact = s.replace("_", "")
    if compact in _SCENE_ALIASES:
        return _SCENE_ALIASES[compact]
    # Unify VKITTI2 weather/camera variants like scene01_clone / scene01_rain -> scene01
    m_vk = re.match(r"^(scene\d{2})(?:_.*)?$", s)
    if m_vk:
        return m_vk.group(1)
    # Unify Art-Kubric numeric IDs to 4-digit zero-padded string (e.g. 14 -> 0014)
    if re.fullmatch(r"\d{1,5}", s):
        return f"{int(s):04d}"
    # Unify fancy20_a11 / a11 -> a11
    m_f20 = re.match(r"^(?:fancy20_)?(a\d{2})$", s)
    if m_f20:
        return m_f20.group(1)
    # Unify TartanAir case/punctuation variants (e.g., JapaneseAlley == japanesealley)
    return compact if "_" not in s or s.startswith(("japanese", "seasons", "western", "car")) else s


def canonical_world_id(dataset: str, scene: str) -> str:
    """Return canonical `<dataset_family>/<canonical_scene>` world identity key."""
    ds_raw = dataset.strip().lower()
    ds = _DATASET_ALIASES.get(ds_raw)
    if ds is None:
        ds = re.sub(r"[^a-z0-9_]+", "_", ds_raw).strip("_")
    # Handle slash-prefixed scene names like "art-kubric/0014" or "vkitti2/Scene01/clone"
    scene_parts = [p for p in scene.strip().split("/") if p]
    if len(scene_parts) >= 2 and scene_parts[0].lower() in _DATASET_ALIASES:
        ds = _DATASET_ALIASES[scene_parts[0].lower()]
        scene_tok = canonical_scene_token(scene_parts[1])
    else:
        scene_tok = canonical_scene_token(scene_parts[0] if scene_parts else scene)
    # Cross-dataset canonicalization for known aliases
    if scene_tok == "office" and ds in {"tartan", "opencwm", "solarrenderer"}:
        ds = "tartan"
    if scene_tok in {"state_01", "rigid_01", "static_04"} and ds in {"solarrenderer", "opencwm"}:
        ds = "opencwm"
    return f"{ds}/{scene_tok}"


def check_world_eligibility(
    dataset: str,
    scene: str,
    split: str = "test_ready",
) -> dict[str, Any]:
    """Check whether a candidate (dataset, scene) passes Level 1 & Level 2 lineage gates."""
    wid = canonical_world_id(dataset, scene)
    reasons: list[str] = []
    if split == "test_ready":
        if wid in QSA_BLOCKED_WORLDS:
            origin = "qsa_train" if wid in QSA_TRAIN_WORLDS else "qsa_val"
            reasons.append(f"blocked_qsa_overlap:{origin}")
        if wid in LEGACY_DEV_WORLDS:
            reasons.append("blocked_legacy_dev_scene")
    eligible = len(reasons) == 0
    return {
        "world_id": wid,
        "split": split,
        "eligible": eligible,
        "reasons": reasons,
        "in_registered_unseen_pool": (
            wid in UNSEEN_VKITTI2_WORLDS or wid in UNSEEN_FANCY20_WORLDS
        ),
    }


def filter_art_kubric_scene_ids(scene_ids: Iterable[str]) -> dict[str, list[str]]:
    """Strictly separate Art-Kubric scene IDs against the 13 QSA-trained scenes."""
    kept: list[str] = []
    excluded: list[str] = []
    seen: set[str] = set()
    for raw in scene_ids:
        norm = canonical_scene_token(str(raw))
        if norm in seen:
            continue
        seen.add(norm)
        if norm in QSA_TRAIN_ART_KUBRIC_IDS:
            excluded.append(norm)
        else:
            kept.append(norm)
    return {
        "eligible": sorted(kept),
        "excluded_qsa_train": sorted(excluded),
        "qsa_blocklist_count": len(QSA_TRAIN_ART_KUBRIC_IDS),
    }


def validate_manifest_dedup(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Enforce Level 1–3 dedup across a v3 manifest:
    - No QSA / legacy-dev leakage in `test_ready`
    - Each `world_id` has at most ONE `primary_track` across `test_ready` (no cross-track double-counting)
    - Unique `episode_id` across the entire manifest
    """
    errors: list[str] = []
    seen_episode_ids: set[str] = set()
    world_to_tracks: dict[str, set[int]] = defaultdict(set)
    track_worlds: dict[int, set[str]] = defaultdict(set)
    track_episodes: Counter[int] = Counter()

    for ep in episodes:
        eid = ep.get("episode_id", "")
        if not eid:
            errors.append("Missing episode_id")
            continue
        if eid in seen_episode_ids:
            errors.append(f"Duplicate episode_id: {eid}")
        seen_episode_ids.add(eid)

        split = ep.get("split", "")
        ds = ep.get("source_dataset", "")
        scene = ep.get("source_scene", "")
        wid = ep.get("world_id") or canonical_world_id(ds, scene)
        expected_wid = canonical_world_id(ds, scene)
        if wid != expected_wid:
            errors.append(f"{eid}: world_id '{wid}' != canonical '{expected_wid}'")

        if split == "test_ready":
            chk = check_world_eligibility(ds, scene, split="test_ready")
            if not chk["eligible"]:
                errors.append(f"{eid}: lineage violation {chk['reasons']} ({wid})")
            track = ep.get("primary_track")
            if track not in TRACK_DEFINITIONS:
                errors.append(f"{eid}: invalid primary_track {track!r}")
            else:
                world_to_tracks[wid].add(int(track))
                track_worlds[int(track)].add(wid)
                track_episodes[int(track)] += 1

    for wid, tracks in sorted(world_to_tracks.items()):
        if len(tracks) > 1:
            errors.append(
                f"Cross-track double-counting violation: world_id '{wid}' assigned to multiple primary tracks {sorted(tracks)}"
            )

    all_worlds = set().union(*track_worlds.values()) if track_worlds else set()
    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "independent_test_worlds": len(all_worlds),
        "per_track_independent_worlds": {t: len(track_worlds[t]) for t in sorted(TRACK_DEFINITIONS)},
        "per_track_episodes": {t: track_episodes[t] for t in sorted(TRACK_DEFINITIONS)},
        "quota_gaps": {
            t: max(0, TRACK_DEFINITIONS[t]["target_independent_worlds"] - len(track_worlds[t]))
            for t in sorted(TRACK_DEFINITIONS)
        },
    }


def write_json_atomic(path: Path | str, payload: dict[str, Any]) -> Path:
    """Atomically write JSON after enforcing protected output path guards."""
    target = assert_safe_output_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(target)
    return target
