#!/usr/bin/env python3
"""Model-agnostic MemBench v3 evaluator supporting both Pure RGB/Action WMs and White-Box CWMs.

Key upgrades over v1/v2:
- Completely de-coupled from SolarRenderer (`encoded.safetensors`, hardcoded 832x480, 17-frame chunks,
  and hardcoded Plaza DOOR ROI are all removed).
- Enforces the Hard Ground-Truth RGB contract:
  * Photoreal tracks ALWAYS score against original dataset GT RGB + locked masks (`reference_mode='gt_rgb'`).
  * `shared_first_visit` is allowed ONLY for `whitebox_diagnostic` episodes without external RGB GT
    (or explicitly tagged as a secondary same-backbone ablation).
- Resolution-adaptive: accepts any model's native resolution within 5% aspect ratio tolerance and
  projects masks to canonical evaluation space cleanly.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
from PIL import Image

import metric_kernels_v3 as mk
from lineage_v3 import assert_safe_output_path, write_json_atomic
from schema_v3 import VALID_EDIT_MODES, validate_episode

try:
    import av  # type: ignore
except ImportError:
    av = None


def load_frames_flexible(
    path: Path,
    indices: set[int],
    expected_count: int,
    canonical_size: tuple[int, int],
    min_short_side: int = 64,
    aspect_tol: float = 0.05,
    scan_all_visitor=None,
) -> tuple[dict[int, np.ndarray], tuple[int, int]]:
    """Load requested frames from .npy, image directory, or video file at native model resolution."""
    if any(not 0 <= i < expected_count for i in indices):
        raise ValueError(f"Requested frame ordinal out of range [0, {expected_count})")

    path = Path(path)
    if path.suffix == ".npy":
        arr = np.load(path, allow_pickle=False, mmap_mode="r")
        if arr.ndim != 4 or arr.shape[-1] != 3 or arr.dtype != np.uint8:
            raise ValueError(f"Expected uint8 [T, H, W, 3] .npy, got {arr.shape}/{arr.dtype}")
        if len(arr) != expected_count:
            raise ValueError(f"Expected {expected_count} frames, got {len(arr)}")
        sub_size = (int(arr.shape[2]), int(arr.shape[1]))
        if min(sub_size) < min_short_side:
            raise ValueError(f"Resolution {sub_size} below min_short_side={min_short_side}")
        mk.check_aspect_ratio(sub_size, canonical_size, max_rel_diff=aspect_tol)
        if scan_all_visitor is not None:
            for t in range(expected_count):
                scan_all_visitor(t, np.asarray(arr[t]))
        return {i: np.asarray(arr[i], dtype=np.uint8) for i in indices}, sub_size

    if path.is_dir():
        indexed: dict[int, Path] = {}
        for f in path.iterdir():
            if f.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
                continue
            m = re.search(r"(\d+)$", f.stem)
            if not m or int(m.group(1)) in indexed:
                raise ValueError(f"Invalid or duplicate frame ordinal: {f}")
            indexed[int(m.group(1))] = f
        if set(indexed) != set(range(expected_count)):
            raise ValueError(f"Frame directory must contain exact ordinals 0..{expected_count - 1}")
        selected: dict[int, np.ndarray] = {}
        sub_size: tuple[int, int] | None = None
        iter_indices = range(expected_count) if scan_all_visitor is not None else sorted(indices)
        for i in iter_indices:
            with Image.open(indexed[i]) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            cur_size = (int(rgb.shape[1]), int(rgb.shape[0]))
            if sub_size is None:
                if min(cur_size) < min_short_side:
                    raise ValueError(f"Resolution {cur_size} below min_short_side={min_short_side}")
                mk.check_aspect_ratio(cur_size, canonical_size, max_rel_diff=aspect_tol)
                sub_size = cur_size
            elif cur_size != sub_size:
                raise ValueError(f"Inconsistent frame resolution at {i}: {cur_size} vs {sub_size}")
            if scan_all_visitor is not None:
                scan_all_visitor(i, rgb)
            if i in indices:
                selected[i] = rgb
        assert sub_size is not None
        return selected, sub_size

    if av is None:
        raise RuntimeError(f"PyAV not installed; cannot decode video file {path}. Provide .npy or frame dir.")
    selected = {}
    total = 0
    sub_size = None
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        sub_size = (int(stream.width), int(stream.height))
        if min(sub_size) < min_short_side:
            raise ValueError(f"Resolution {sub_size} below min_short_side={min_short_side}")
        mk.check_aspect_ratio(sub_size, canonical_size, max_rel_diff=aspect_tol)
        stream.thread_type = "AUTO"
        for i, frame in enumerate(container.decode(stream)):
            total += 1
            if i in indices or scan_all_visitor is not None:
                rgb = frame.to_ndarray(format="rgb24")
                if scan_all_visitor is not None:
                    scan_all_visitor(i, rgb)
                if i in indices:
                    selected[i] = rgb
    if total != expected_count:
        raise ValueError(f"Expected {expected_count} decoded frames, got {total}")
    return selected, sub_size


def _align_to_mask(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    return mk.resize_rgb(frame, w, h)


def _score_static_or_realworld(
    gen_frames: dict[int, np.ndarray],
    ref_frames: dict[int, np.ndarray],
    episode: dict[str, Any],
    masks_path: Path | None,
    scorer: mk.PerceptualScorer,
) -> dict[str, Any]:
    """Score Track 1 / Track 4 / Track 6 revisit pairs with BOTH GT-anchored and self-consistency metrics."""
    pairs = episode["annotations"]["eval_pairs"]
    mask_data = np.load(masks_path, allow_pickle=False) if masks_path is not None else None
    try:
        gt_pair_rows: list[dict[str, Any]] = []
        self_pair_rows: list[dict[str, Any]] = []
        gt_rois_a, gt_rois_b = [], []
        self_rois_a, self_rois_b = [], []
        first_fidelity_psnrs: list[float] = []

        for idx, pair in enumerate(pairs):
            tf, tr = int(pair["first"]), int(pair["return"])
            gen_f, gen_r = gen_frames[tf], gen_frames[tr]
            ref_f, ref_r = ref_frames[tf], ref_frames[tr]

            if mask_data is not None and "return" in mask_data:
                m_ret = mask_data["return"][idx].astype(bool)
                m_first = mask_data["first"][idx].astype(bool) if "first" in mask_data else m_ret
            else:
                h, w = ref_r.shape[:2]
                yy, xx = np.ogrid[:h, :w]
                m_ret = (xx >= 0.14 * w) & (xx < 0.86 * w) & (yy >= 0.14 * h) & (yy < 0.93 * h)
                m_first = m_ret

            gen_r_al = _align_to_mask(gen_r, m_ret)
            ref_r_al = _align_to_mask(ref_r, m_ret)
            gen_f_al = _align_to_mask(gen_f, m_first)
            ref_f_al = _align_to_mask(ref_f, m_first)

            # 1) Unified GT-anchored return score: generated return vs GT return
            gt_pix = mk.masked_metrics(ref_r_al, gen_r_al, m_ret)
            gt_pair_rows.append({"first": tf, "return": tr, **gt_pix})
            gt_rois_a.append(mk.roi(ref_r_al, m_ret))
            gt_rois_b.append(mk.roi(gen_r_al, m_ret))

            # 2) First-visit fidelity guardrail (prevents static/blurry collapse cheating)
            first_pix = mk.masked_metrics(ref_f_al, gen_f_al, m_first)
            first_fidelity_psnrs.append(first_pix["psnr_db"])

            # 3) Visit-to-visit self-consistency: generated first vs generated return
            gen_f_on_ret = _align_to_mask(gen_f, m_ret)
            self_pix = mk.masked_metrics(gen_f_on_ret, gen_r_al, m_ret)
            self_pair_rows.append({"first": tf, "return": tr, **self_pix})
            self_rois_a.append(mk.roi(gen_f_on_ret, m_ret))
            self_rois_b.append(mk.roi(gen_r_al, m_ret))
    finally:
        if mask_data is not None:
            mask_data.close()

    gt_lp = scorer.lpips(gt_rois_a, gt_rois_b)
    gt_dn = scorer.patch_cosine(gt_rois_a, gt_rois_b)
    sf_lp = scorer.lpips(self_rois_a, self_rois_b)
    sf_dn = scorer.patch_cosine(self_rois_a, self_rois_b)

    return {
        "gt_roi_psnr_db": float(mean(r["psnr_db"] for r in gt_pair_rows)),
        "gt_roi_mae": float(mean(r["masked_mae"] for r in gt_pair_rows)),
        "gt_roi_ssim": float(mean(r["local_ssim"] for r in gt_pair_rows)),
        "gt_roi_lpips": float(mean(gt_lp)) if gt_lp is not None else None,
        "gt_roi_dinov2": float(mean(gt_dn)) if gt_dn is not None else None,
        "self_roi_psnr_db": float(mean(r["psnr_db"] for r in self_pair_rows)),
        "self_roi_lpips": float(mean(sf_lp)) if sf_lp is not None else None,
        "self_roi_dinov2": float(mean(sf_dn)) if sf_dn is not None else None,
        "first_visit_psnr_db": float(mean(first_fidelity_psnrs)),
        "pairs": len(gt_pair_rows),
    }


def _score_dynamic_rigid(
    gen_frames: dict[int, np.ndarray],
    ref_frames: dict[int, np.ndarray],
    episode: dict[str, Any],
    masks_path: Path,
    scorer: mk.PerceptualScorer,
) -> dict[str, Any]:
    """Score Track 2: Moving Object Recall (MOR) + Stale-Ghost Ratio (SGR) at exact old-location masks."""
    pairs = episode["annotations"]["eval_pairs"]
    with np.load(masks_path, allow_pickle=False) as data:
        ma = data["first"].astype(bool)
        mb = data["return"].astype(bool)
        old = data["old_location"].astype(bool)

    mor_hists, sgr_hists, gt_psnrs = [], [], []
    fa_rois, rb_rois, old_rois, bg_rois = [], [], [], []
    for idx, pair in enumerate(pairs):
        tf, tr = int(pair["first"]), int(pair["return"])
        m_a, m_b, m_old = ma[idx], mb[idx], old[idx]
        if (m_b & m_old).any():
            raise ValueError(f"Track 2 mask overlap between return and old_location at pair {idx}")
        ref_f = _align_to_mask(ref_frames[tf], m_a)
        gen_r = _align_to_mask(gen_frames[tr], m_b)
        ref_r = _align_to_mask(ref_frames[tr], m_b)
        bg_mask, _, _ = mk.nearby_background(m_old, m_b)

        gt_psnrs.append(mk.masked_metrics(ref_r, gen_r, m_b)["psnr_db"])
        mor_hists.append(mk.histogram_intersection(ref_f[m_a], gen_r[m_b]))
        sgr_hists.append(
            mk.histogram_intersection(ref_f[m_a], gen_r[m_old])
            - mk.histogram_intersection(gen_r[m_old], gen_r[bg_mask])
        )
        fa_rois.append(mk.roi(ref_f, m_a))
        rb_rois.append(mk.roi(gen_r, m_b))
        old_rois.append(mk.roi(gen_r, m_old))
        bg_rois.append(mk.roi(gen_r, bg_mask))

    lp = scorer.lpips(fa_rois, rb_rois, mask_background=True)
    dn = scorer.patch_cosine(fa_rois, rb_rois, mask_background=True)
    dn_ghost = scorer.patch_cosine(fa_rois, old_rois, mask_background=True)
    dn_clean = scorer.patch_cosine(old_rois, bg_rois, mask_background=True)
    return {
        "mor_gt_psnr_db": float(mean(gt_psnrs)),
        "mor_histogram": float(mean(mor_hists)),
        "mor_lpips": float(mean(lp)) if lp is not None else None,
        "mor_dinov2": float(mean(dn)) if dn is not None else None,
        "sgr_excess_histogram": float(mean(sgr_hists)),
        "sgr_excess_dinov2": float(mean(dn_ghost) - mean(dn_clean)) if (dn_ghost and dn_clean) else None,
        "pairs": len(pairs),
    }


def _score_state_edit(
    gen_frames: dict[int, np.ndarray],
    ref_frames: dict[int, np.ndarray],
    episode: dict[str, Any],
    masks_path: Path,
    edit_mode: str,
) -> dict[str, Any]:
    """Score Track 3: Off-Screen State Edit (SAR AP, UCR, Context SSIM, plus GT edit fidelity)."""
    if edit_mode not in VALID_EDIT_MODES:
        raise ValueError(f"Track 3 edit_mode must be in {sorted(VALID_EDIT_MODES)}, got {edit_mode!r}")
    pairs = episode["annotations"]["eval_pairs"]
    with np.load(masks_path, allow_pickle=False) as data:
        changed = data["changed"].astype(bool)
        context = data["context"].astype(bool)

    rows = []
    for idx, pair in enumerate(pairs):
        tf, tr = int(pair["first"]), int(pair["return"])
        m_ch, m_ctx = changed[idx], context[idx]
        if (m_ch & m_ctx).any() or not m_ch.any() or not m_ctx.any():
            raise ValueError(f"Invalid changed/context masks at pair {idx}")
        ref_before = _align_to_mask(ref_frames[tf], m_ch)
        ref_after = _align_to_mask(ref_frames[tr], m_ch)
        gen_after = _align_to_mask(gen_frames[tr], m_ch)

        amplitude = np.abs(ref_before.astype(np.int16) - gen_after.astype(np.int16)).mean(axis=-1)
        ctx_pix = mk.masked_metrics(ref_before, gen_after, m_ctx)
        edit_gt_pix = mk.masked_metrics(ref_after, gen_after, m_ch)
        rows.append(
            {
                "first": tf,
                "return": tr,
                "sar_ap": mk.exact_ap(m_ch, amplitude, m_ch | m_ctx),
                "ucr": 1.0 - ctx_pix["masked_mae"],
                "context_ssim": ctx_pix["local_ssim"],
                "edit_gt_psnr_db": edit_gt_pix["psnr_db"],
            }
        )
    return {
        "edit_mode": edit_mode,
        "sar_ap": float(mean(r["sar_ap"] for r in rows)),
        "ucr": float(mean(r["ucr"] for r in rows)),
        "context_ssim": float(mean(r["context_ssim"] for r in rows)),
        "edit_gt_psnr_db": float(mean(r["edit_gt_psnr_db"] for r in rows)),
        "pairs": len(rows),
    }


def _score_stationary_and_exposure(
    gen_frames: dict[int, np.ndarray],
    luma_trace: list[dict[str, float]],
    episode: dict[str, Any],
) -> dict[str, Any]:
    """Score Track 5: Generalized per-scene stationary ROI jitter + full-sequence exposure drift."""
    roi_box = episode["annotations"]["stationary_roi"]
    pairs = episode["annotations"]["eval_pairs"]
    rgbs, cannys = [], []
    for pair in pairs:
        tf, tr = int(pair["first"]), int(pair["return"])
        a = mk.crop_norm(gen_frames[tf], roi_box)
        b = mk.crop_norm(gen_frames[tr], roi_box)
        rgb_l1, canny_px = mk.edge_difference(a, b)
        rgbs.append(rgb_l1)
        if canny_px is not None:
            cannys.append(canny_px)

    clipped = [row["clipped_fraction"] for row in luma_trace]
    means = [row["mean"] for row in luma_trace]
    luma_drift = float(max(abs(m - means[0]) for m in means)) if means else None
    return {
        "stationary_roi": roi_box,
        "stationary_rgb_l1": mk.stats(rgbs),
        "structural_canny_px": mk.stats(cannys),
        "overexposure_clipped_mean": float(mean(clipped)) if clipped else None,
        "overexposure_clipped_max": float(max(clipped)) if clipped else None,
        "luma_drift_max_abs": luma_drift,
        "pairs": len(pairs),
    }


def score_episode(
    episode: dict[str, Any],
    submission_path: Path | str,
    asset_root: Path | str,
    reference_override: Path | str | None = None,
    weights_dir: Path | str | None = None,
    edit_mode: str = "text_edit",
    runtime_stats: dict[str, Any] | None = None,
    device: str = "cpu",
    min_short_side: int = 64,
) -> dict[str, Any]:
    """Score a single model submission against a validated MemBench v3 Canonical World Episode."""
    errs = validate_episode(episode)
    if errs:
        raise ValueError(f"Episode contract validation failed: {errs}")

    root = Path(asset_root)
    track = int(episode["primary_track"])
    domain = episode["domain"]
    ref_mode = episode["reference_mode"]
    canonical_size = tuple(episode["native_resolution"])
    total_frames = int(episode["frames"])

    # Enforce Hard GT-RGB rule: photoreal tracks MUST NOT silently substitute a non-GT reference.
    if domain == "photoreal":
        if reference_override is not None:
            raise ValueError(
                "Hard contract violation: photoreal episodes MUST be scored against canonical media.gt_rgb_path "
                "(reference_override is forbidden on photoreal tracks)."
            )
        ref_path = root / episode["media"]["gt_rgb_path"]
    else:
        ref_path = Path(reference_override) if reference_override is not None else (
            root / episode["media"]["gt_rgb_path"] if episode["media"].get("gt_rgb_path") else Path(submission_path)
        )

    pairs = episode["annotations"]["eval_pairs"]
    needed = {int(p["first"]) for p in pairs} | {int(p["return"]) for p in pairs}

    luma_trace: list[dict[str, float]] = []
    visitor = (lambda _t, f: luma_trace.append(mk.luma_stats(f))) if track == 5 else None

    gen_frames, sub_size = load_frames_flexible(
        Path(submission_path),
        indices=needed,
        expected_count=total_frames,
        canonical_size=canonical_size,
        min_short_side=min_short_side,
        scan_all_visitor=visitor,
    )
    ref_frames, ref_size = load_frames_flexible(
        ref_path,
        indices=needed,
        expected_count=total_frames,
        canonical_size=canonical_size,
        min_short_side=min_short_side,
    )

    masks_rel = episode["annotations"].get("masks_path")
    masks_path = (root / masks_rel) if masks_rel else None
    scorer = mk.PerceptualScorer(Path(weights_dir) if weights_dir else None, device=device)

    if track in (1, 4, 6):
        metrics = _score_static_or_realworld(gen_frames, ref_frames, episode, masks_path, scorer)
    elif track == 2:
        assert masks_path is not None
        metrics = _score_dynamic_rigid(gen_frames, ref_frames, episode, masks_path, scorer)
    elif track == 3:
        assert masks_path is not None
        metrics = _score_state_edit(gen_frames, ref_frames, episode, masks_path, edit_mode=edit_mode)
    elif track == 5:
        metrics = _score_stationary_and_exposure(gen_frames, luma_trace, episode)
    else:
        raise ValueError(f"Unsupported track {track}")

    return {
        "episode_id": episode["episode_id"],
        "world_id": episode["world_id"],
        "primary_track": track,
        "domain": domain,
        "reference_mode": ref_mode,
        "canonical_resolution": list(canonical_size),
        "submission_resolution": list(sub_size),
        "reference_resolution": list(ref_size),
        "metrics": metrics,
        "runtime": runtime_stats or {},
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Score a MemBench v3 submission against a canonical episode.")
    p.add_argument("--episode", type=Path, required=True, help="Path to episode.json")
    p.add_argument("--submission", type=Path, required=True, help="Path to .npy, frame dir, or .mp4")
    p.add_argument("--asset-root", type=Path, required=True, help="Root directory for episode relative paths")
    p.add_argument("--weights", type=Path, default=None, help="Optional eval_weights dir (AlexNet/LPIPS/DINOv2)")
    p.add_argument("--edit-mode", choices=sorted(VALID_EDIT_MODES), default="text_edit")
    p.add_argument("--output", type=Path, required=True, help="Output JSON path (protected paths blocked)")
    args = p.parse_args()

    assert_safe_output_path(args.output)
    episode = json.loads(args.episode.read_text())
    result = score_episode(
        episode=episode,
        submission_path=args.submission,
        asset_root=args.asset_root,
        weights_dir=args.weights,
        edit_mode=args.edit_mode,
    )
    write_json_atomic(args.output, result)


if __name__ == "__main__":
    main()
