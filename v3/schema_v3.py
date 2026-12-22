"""Renderer-agnostic Canonical World Episode schema validator for MemBench v3.

Hard contracts enforced here:
1. Zero SolarRenderer coupling in canonical episode definitions (`encoded.safetensors` forbidden).
2. Unified Ground-Truth RGB rule:
   - ALL photorealistic episodes (`domain == "photoreal"`) MUST use `reference_mode == "gt_rgb"`.
   - `shared_first_visit` (Shared Bare) is ONLY allowed for `domain == "whitebox_diagnostic"`
     episodes that have no external photorealistic RGB ground truth.
3. Non-anchor revisit isolation (`t_first >= prefix_frames + min_anchor_gap`) and Track 3
   strict off-screen edit verification (`edit_offscreen_verified == True`).
4. Generalized per-scene `stationary_roi` for Track 5 (no hardcoded Plaza `DOOR`).
5. Explicit Hugging Face credential policy metadata (isolated `HF_HOME`).
"""

from __future__ import annotations

from typing import Any

from lineage_v3 import TRACK_DEFINITIONS, canonical_world_id, check_world_eligibility

SCHEMA_VERSION = "membench.v3.episode.1"
MANIFEST_SCHEMA_VERSION = "membench.v3.manifest.1"

VALID_SPLITS = frozenset({"dev", "test_ready", "diagnostic_stress"})
VALID_DOMAINS = frozenset({"photoreal", "whitebox_diagnostic"})
VALID_REFERENCE_MODES = frozenset({"gt_rgb", "shared_first_visit"})
VALID_LOOP_TYPES = frozenset({"natural_loop", "palindrome_diagnostic", "stationary_hold", "dynamic_revisit"})
VALID_PAIR_TYPES = frozenset({"exact_pose", "near_pose_reproj", "novel_viewpoint_revisit", "stationary_boundary"})
VALID_EDIT_TYPES = frozenset({"add", "remove", "state_toggle", "swap_recolor"})
VALID_EDIT_MODES = frozenset({"text_edit", "proxy_edit"})

# SolarRenderer / internal legacy keys strictly forbidden inside canonical v3 episodes.
FORBIDDEN_SOLAR_KEYS = frozenset(
    {
        "encoded_condition",
        "encoded_safetensors",
        "bare_rollout_sha256",
        "bare_rgb_file_sha256",
        "solar_proxy_size",
        "solar_encoded",
    }
)

DEFAULT_MIN_ANCHOR_GAP_FRAMES = 12
DEFAULT_MIN_DETOUR_FRAMES = 48


def _check_roi_box(box: Any, label: str, errors: list[str]) -> None:
    if (
        not isinstance(box, (list, tuple))
        or len(box) != 4
        or not all(isinstance(v, (int, float)) for v in box)
    ):
        errors.append(f"{label} must be [left, top, right, bottom] floats in [0, 1]")
        return
    left, top, right, bottom = box
    if not (0.0 <= left < right <= 1.0 and 0.0 <= top < bottom <= 1.0):
        errors.append(f"{label} invalid normalized bounds: {box}")


def validate_episode(ep: dict[str, Any]) -> list[str]:
    """Validate a single Canonical World Episode record. Returns a list of error strings."""
    errors: list[str] = []

    # 0. Reject SolarRenderer leakage keys and encoded.safetensors subjects.
    bad_keys = sorted(FORBIDDEN_SOLAR_KEYS & set(ep.keys()))
    if bad_keys:
        errors.append(f"Forbidden SolarRenderer-coupled keys present: {bad_keys}")
    if "encoded.safetensors" in str(ep.get("sha256_subject", "")).lower():
        errors.append("Canonical v3 episode must not bind sha256_subject to encoded.safetensors")

    # 1. Core metadata
    if ep.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version must be '{SCHEMA_VERSION}', got {ep.get('schema_version')!r}")
    eid = ep.get("episode_id")
    if not isinstance(eid, str) or not eid.strip():
        errors.append("episode_id must be a non-empty string")

    split = ep.get("split")
    if split not in VALID_SPLITS:
        errors.append(f"split must be one of {sorted(VALID_SPLITS)}, got {split!r}")

    track = ep.get("primary_track")
    if track not in TRACK_DEFINITIONS:
        errors.append(f"primary_track must be in 1..6, got {track!r}")

    ds = ep.get("source_dataset", "")
    scene = ep.get("source_scene", "")
    if not isinstance(ds, str) or not ds.strip() or not isinstance(scene, str) or not scene.strip():
        errors.append("source_dataset and source_scene must be non-empty strings")
    else:
        expected_wid = canonical_world_id(ds, scene)
        if ep.get("world_id") != expected_wid:
            errors.append(f"world_id '{ep.get('world_id')}' does not match canonical '{expected_wid}'")
        if split == "test_ready":
            chk = check_world_eligibility(ds, scene, split="test_ready")
            if not chk["eligible"]:
                errors.append(f"Lineage gate failed for {expected_wid}: {chk['reasons']}")

    # 2. Hard Ground-Truth RGB vs Shared Bare domain contract
    domain = ep.get("domain")
    ref_mode = ep.get("reference_mode")
    if domain not in VALID_DOMAINS:
        errors.append(f"domain must be one of {sorted(VALID_DOMAINS)}, got {domain!r}")
    if ref_mode not in VALID_REFERENCE_MODES:
        errors.append(f"reference_mode must be one of {sorted(VALID_REFERENCE_MODES)}, got {ref_mode!r}")

    media = ep.get("media") or {}
    if domain == "photoreal":
        if ref_mode != "gt_rgb":
            errors.append(
                "Hard contract violation: photoreal episodes MUST use reference_mode='gt_rgb' "
                "(shared_first_visit is restricted to whitebox_diagnostic subsets without external GT RGB)"
            )
        if not media.get("gt_rgb_path"):
            errors.append("photoreal episodes MUST specify media.gt_rgb_path")
    elif domain == "whitebox_diagnostic":
        if ref_mode == "gt_rgb" and not media.get("gt_rgb_path"):
            errors.append("reference_mode='gt_rgb' requires media.gt_rgb_path")

    # 3. Video timing & resolution (no hardcoded 832x480 / 17-frame / 24 FPS assumption)
    res = ep.get("native_resolution")
    if (
        not isinstance(res, (list, tuple))
        or len(res) != 2
        or not all(isinstance(v, int) and v >= 64 for v in res)
    ):
        errors.append(f"native_resolution must be [width, height] ints >= 64, got {res!r}")

    frames = ep.get("frames")
    fps = ep.get("fps")
    prefix_frames = ep.get("prefix_frames", 1)
    if not isinstance(frames, int) or frames < 16:
        errors.append(f"frames must be int >= 16, got {frames!r}")
    if not isinstance(fps, (int, float)) or fps <= 0:
        errors.append(f"fps must be positive number, got {fps!r}")
    if not isinstance(prefix_frames, int) or prefix_frames < 1 or (isinstance(frames, int) and prefix_frames >= frames):
        errors.append(f"prefix_frames must be int in [1, frames-1], got {prefix_frames!r}")

    # 4. Control channels (universal Pose + continuous/discrete Actions)
    control = ep.get("control") or {}
    if not control.get("cameras_path"):
        errors.append("control.cameras_path is required")
    if not control.get("actions_continuous_path"):
        errors.append("control.actions_continuous_path is required for pose/action WMs")

    # 5. Geometry & annotations
    annotations = ep.get("annotations") or {}
    eval_pairs = annotations.get("eval_pairs")
    if not isinstance(eval_pairs, list) or not eval_pairs:
        errors.append("annotations.eval_pairs must be a non-empty list")
    else:
        min_gap = int(ep.get("min_anchor_gap_frames", DEFAULT_MIN_ANCHOR_GAP_FRAMES))
        min_detour = int(ep.get("min_detour_frames", 1 if track == 5 else DEFAULT_MIN_DETOUR_FRAMES))
        for idx, pair in enumerate(eval_pairs):
            if not isinstance(pair, dict):
                errors.append(f"eval_pairs[{idx}] must be an object")
                continue
            tf, tr = pair.get("first"), pair.get("return")
            if not (isinstance(tf, int) and isinstance(tr, int)):
                errors.append(f"eval_pairs[{idx}] first/return must be ints")
                continue
            if isinstance(frames, int) and not (0 <= tf < tr < frames):
                errors.append(f"eval_pairs[{idx}] out of range [0, {frames}): ({tf}, {tr})")
            if track != 5 and isinstance(prefix_frames, int) and tf < prefix_frames + min_gap:
                errors.append(
                    f"eval_pairs[{idx}] violates non-anchor isolation: first={tf} < prefix({prefix_frames})+gap({min_gap})"
                )
            if (tr - tf) < min_detour:
                errors.append(
                    f"eval_pairs[{idx}] detour too short: {tr - tf} < min_detour({min_detour})"
                )
            ptype = pair.get("pair_type")
            if ptype not in VALID_PAIR_TYPES:
                errors.append(f"eval_pairs[{idx}] invalid pair_type: {ptype!r}")

    # 6. Track-specific contracts
    if track == 2:
        if not annotations.get("masks_path"):
            errors.append("Track 2 requires annotations.masks_path with first/return/old_location masks")
        if annotations.get("target_visible_in_prefix") is not False:
            errors.append("Track 2 requires annotations.target_visible_in_prefix == False (no f0 leakage)")
    elif track == 3:
        if not annotations.get("masks_path"):
            errors.append("Track 3 requires annotations.masks_path with changed/context masks")
        if not control.get("events_path"):
            errors.append("Track 3 requires control.events_path (off-screen edit log)")
        if annotations.get("edit_offscreen_verified") is not True:
            errors.append("Track 3 requires annotations.edit_offscreen_verified == True")
        edit_type = annotations.get("edit_type")
        if edit_type not in VALID_EDIT_TYPES:
            errors.append(f"Track 3 edit_type must be in {sorted(VALID_EDIT_TYPES)}, got {edit_type!r}")
    elif track == 5:
        if "stationary_roi" not in annotations:
            errors.append("Track 5 requires per-scene annotations.stationary_roi (no hardcoded Plaza DOOR)")
        else:
            _check_roi_box(annotations["stationary_roi"], "annotations.stationary_roi", errors)
    elif track == 6:
        if domain != "photoreal" or ref_mode != "gt_rgb":
            errors.append("Track 6 (Real-World Zero-Shot) MUST be photoreal with reference_mode='gt_rgb'")
        if ep.get("is_real_world") is not True:
            errors.append("Track 6 requires is_real_world == True")

    return errors


def validate_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    """Validate a complete MemBench v3 manifest including per-episode and cross-manifest dedup rules."""
    from lineage_v3 import validate_manifest_dedup

    errors: list[str] = []
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        errors.append(
            f"manifest.schema_version must be '{MANIFEST_SCHEMA_VERSION}', got {manifest.get('schema_version')!r}"
        )
    hf_policy = manifest.get("hf_policy") or {}
    if not isinstance(hf_policy.get("approved_account"), str) or not hf_policy["approved_account"].strip():
        errors.append("manifest.hf_policy.approved_account must be a non-empty string")
    if hf_policy.get("forbid_root_cache") is not True:
        errors.append("manifest.hf_policy.forbid_root_cache must be True")

    episodes = manifest.get("episodes")
    if not isinstance(episodes, list):
        return {"valid": False, "errors": errors + ["manifest.episodes must be a list"]}

    for ep in episodes:
        eid = ep.get("episode_id", "<unnamed>")
        for err in validate_episode(ep):
            errors.append(f"[{eid}] {err}")

    dedup = validate_manifest_dedup(episodes)
    errors.extend(dedup["errors"])
    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "summary": {k: v for k, v in dedup.items() if k != "errors"},
    }
