#!/usr/bin/env python3
"""Score arbitrary decoded CWM-MemBench submissions using the locked manifest."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean
import tempfile
import time

import av
import cv2
import numpy as np

import metric_kernels as k


METRICS = ("static_roi", "depth_roi", "mor", "state", "stationary", "exposure", "boundary")
DOOR = (.295, .185, .62, .60)
EXPOSURE_WEIGHTS = np.asarray((.2126, .7152, .0722))
MANIFEST_NAME = "cwm_membench_v2_manifest.json"


def default_manifest():
    source = Path(__file__).resolve()
    candidates = (
        source.with_name(MANIFEST_NAME),
        source.parents[2] / "results" / "cwm_membench_v2" / MANIFEST_NAME,
        Path("/mnt/dataset/cwm_membench_v2/delivery-r2") / MANIFEST_NAME,
    )
    return next((path for path in candidates if path.is_file()), candidates[0])


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked_asset(ref, root):
    source = Path(ref["path"])
    if source.is_absolute():
        relative = source.relative_to("/mnt/dataset")
    else:
        relative = source
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Asset escapes dataset root: {source}")
    if digest(path) != ref["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {source}")
    return path


def save(path, result):
    path = path.resolve()
    if any(
        name.startswith("icml_deep_sidechannel_qsa") or name in {
            "solar_qsa_cache", "cwm_membench_v1", "icml_paper_main_table", "icml_final_blitz",
        }
        for name in path.parts
    ):
        raise ValueError(f"Protected output path: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(payload)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def check_frame(frame, size):
    if frame.shape != (size[1], size[0], 3) or frame.dtype != np.uint8:
        raise ValueError(f"Expected uint8 RGB {size}, got {frame.shape}/{frame.dtype}")


def load_frames(path, indices, count, size, fps, visitor=None):
    """Return requested frames, checking the complete presentation-frame count."""
    if any(not 0 <= i < count for i in indices):
        raise ValueError("A requested presentation ordinal is out of range")
    if path.suffix == ".npy":
        frames = np.load(path, allow_pickle=False, mmap_mode="r")
        if len(frames) != count:
            raise ValueError(f"Expected {count} frames, got {len(frames)}")
        check_frame(frames[0], size)
        if visitor:
            for frame in frames:
                visitor(frame)
        return {i: frames[i] for i in indices}
    if path.is_dir():
        indexed = {}
        for file in path.iterdir():
            if file.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
                continue
            match = re.search(r"(\d+)$", file.stem)
            if not match or int(match[1]) in indexed:
                raise ValueError(f"Missing or duplicate ordinal: {file}")
            indexed[int(match[1])] = file
        if set(indexed) != set(range(count)):
            raise ValueError("Frame directory must have one image per ordinal 0..frames-1")
        selected = {}
        for i in (range(count) if visitor else indices):
            frame = cv2.imread(str(indexed[i]), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f"Unreadable frame: {indexed[i]}")
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            check_frame(frame, size)
            if visitor:
                visitor(frame)
            if i in indices:
                selected[i] = frame
        return selected
    selected = {}
    total = 0
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        if (stream.width, stream.height) != tuple(size) or stream.average_rate != fps:
            raise ValueError(f"Video contract is {size} at {fps} FPS, received "
                             f"{stream.width}×{stream.height} at {stream.average_rate}")
        stream.thread_type = "AUTO"
        for i, rgb in enumerate(video.decode(stream)):
            total += 1
            if i in indices or visitor:
                row = rgb.to_ndarray(format="rgb24")
                if visitor:
                    visitor(row)
                if i in indices:
                    selected[i] = row
    if total != count or selected.keys() != set(indices):
        raise ValueError(f"Expected {count} decoded frames, got {total}")
    return selected


def luma(frame):
    y = frame @ EXPOSURE_WEIGHTS
    return dict(mean=float(y.mean()), p99=float(np.quantile(y, .99)),
                clipped_fraction=float((y >= 250).mean()), dark_fraction=float((y < 40).mean()))


def edge_difference(a, b):
    A, da = k.edge_map(a)
    B, db = k.edge_map(b)
    distance = float((da[B].mean() + db[A].mean()) / 2) if da is not None and db is not None else None
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean() / 255.), distance


def boundary_scores(frames, pairs, roi):
    rows = []
    for i, j in pairs:
        a, b = (k.crop(frames[idx], roi) if roi else frames[idx] for idx in (i, j))
        rgb, canny = edge_difference(a, b)
        rows.append(dict(first=i, second=j, rgb_l1=rgb, vertical_canny_px=canny))
    return dict(pairs=rows, rgb_l1=k.stats([r["rgb_l1"] for r in rows]),
                vertical_canny_px=k.stats([r["vertical_canny_px"] for r in rows
                                           if r["vertical_canny_px"] is not None]))


def state_scores(frames, spec, masks, reference):
    rows = []
    original = spec.get("state_protocol") == "streaming_cwm"
    with np.load(masks, allow_pickle=False) as arrays:
        for (i, j), ordinal in zip(spec["eval_pairs"], spec["mask_indices"], strict=True):
            edit, context = (arrays[key][ordinal].astype(bool) for key in ("changed", "context"))
            if (edit & context).any() or not edit.any() or not context.any():
                raise ValueError(f"Invalid changed/context masks at {ordinal}")
            h, w = edit.shape
            a, b = (cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA) for im in (reference[i], frames[j]))
            dtype = np.float32 if original else np.int16
            amplitude = np.abs(a.astype(dtype) - b).mean(-1)
            pixel = k.masked_metrics(a, b, context)
            rows.append(dict(first=i, second=j, sar_ap=k.exact_ap(edit, amplitude, edit | context),
                             ucr=1. - pixel["masked_mae"], ucr_mae=pixel["masked_mae"],
                             context_ssim=pixel["local_ssim"]))
    result = dict(per_pair=rows, **{key: float(np.mean([r[key] for r in rows]))
                                  for key in ("sar_ap", "ucr", "context_ssim")})
    if original:
        result["ucr"] = 1. - float(np.mean([r["ucr_mae"] for r in rows]))
    return result


def static_scores(frames, spec, masks, scorer, reference=None):
    pairs = spec["eval_pairs"]
    with np.load(masks, allow_pickle=False) as data:
        ma, mb = (data[key][spec["mask_indices"]].astype(bool) for key in ("first", "return"))
    if not np.array_equal(ma, mb):
        raise ValueError("Static masks differ across visits")
    h, w = ma.shape[1:]
    reference = frames if reference is None else reference
    left = [cv2.resize(reference[i], (w, h), interpolation=cv2.INTER_AREA) for i, _ in pairs]
    right = [cv2.resize(frames[j], (w, h), interpolation=cv2.INTER_AREA) for _, j in pairs]
    a, b = ([k.roi(im, mask) for im, mask in zip(images, ma, strict=True)] for images in (left, right))
    errors = [k.masked_metrics(x, y, mask)["masked_mse"] for x, y, mask in zip(left, right, ma, strict=True)]
    mse = np.average(errors, weights=ma.sum((1, 2)))
    return dict(roi_lpips=mean(scorer.lpips(a, b)),
                roi_psnr_db=float(-10*np.log10(max(mse,1e-12))),
                roi_dinov2=mean(scorer.patch_cosine(a, b)))


def depth_scores(frames, reference, spec, geom, scorer):
    matches = []
    pairs = spec["eval_pairs"]
    policy = spec.get("depth_policy", "fusion")
    for i, j in pairs:
        m = k.matched_pixels(geom.parent, {}, {i:reference[i], j:frames[j]}, i, j, scorer)
        shared = m[2] if m else None
        minimum = 400 if policy in ("fusion", "retrieval") else 40000
        if shared is None or shared < minimum:
            if policy != "exact_pose_fallback":
                if policy in ("fusion", "retrieval"):
                    continue
                raise ValueError(f"Insufficient valid depth overlap at {i}→{j}")
            docs = k.read(geom)["frames"]
            if not all(docs[i][name] == docs[j][name] for name in ("K","R","C","native_frame")):
                raise ValueError(f"Fallback requires exact native pose at {i}→{j}")
            a, b = reference[i], frames[j]
            h, w = a.shape[:2]
            y, x = np.ogrid[:h, :w]
            mask = (x >= .14*w) & (x < .86*w) & (y >= .14*h) & (y < .93*h)
            m = ((k.roi(a, mask), k.roi(b, mask)), k.masked_metrics(a,b,mask)["masked_mse"], int(mask.sum()))
        matches.append((i, j, m))
    if not matches:
        raise ValueError("Every frozen depth ROI is empty")
    metrics = k.perceptual_pairs(scorer, [m[0] for _, _, m in matches], True)
    for (i, j, (_, mse, pixels)), result in zip(matches, metrics, strict=True):
        result.update(first=i, second=j, shared_pixels=pixels, psnr_db=float(-10*np.log10(max(mse,1e-12))))
    psnr = (float(-10*np.log10(max(mean(m[1] for _, _, m in matches),1e-12))) if policy == "fusion"
            else mean(x["psnr_db"] for x in metrics))
    return dict(roi_lpips=mean(x["lpips"] for x in metrics), roi_psnr_db=psnr,
                roi_dinov2=mean(x["dino"] for x in metrics), per_pair=metrics)


def hard_dynamic_scores(frames, spec, masks_path, scorer, reference=None):
    """Reproduce the paired new-site and old-site protocol for multiple actors."""
    scales = (1., .9, .8, .7, .6, .5, .4, .35, .3, .25, .2)
    actors = []
    with np.load(masks_path, allow_pickle=False) as data:
        for ordinal, target in enumerate(spec["targets"]):
            masks = [data[f"{name}_{ordinal}"].astype(bool) for name in ("first","return","old")]
            h,w = masks[0].shape[-2:]
            reference = frames if reference is None else reference
            images = [[cv2.resize(view[i],(w,h),interpolation=cv2.INTER_AREA) for i in target[key]]
                      for view, key in ((reference, "first_frames"), (frames, "return_frames"),
                                        (frames, "old_location_frames"))]
            regions = [[k.roi(frame, mask) for frame,mask in zip(ims,ms,strict=True)]
                       for ims,ms in zip(images,masks,strict=True)]
            controls = [k.nearby_background(mask,np.zeros_like(mask),scales=scales) for mask in masks[2]]
            backgrounds = [control[0] for control in controls]
            o,bg = regions[2],[k.roi(im,mask) for im,mask in zip(images[2],backgrounds,strict=True)]
            lpips = scorer.lpips(regions[0],regions[1],mask_background=True)
            dino = scorer.patch_cosine(regions[0],regions[1],mask_background=True)
            ghost = scorer.patch_cosine(regions[0],o,mask_background=True)
            clean = scorer.patch_cosine(o,bg,mask_background=True)
            rows = []
            for i,(a,b,c,ma,mb,mc,bc) in enumerate(zip(*images,*masks,backgrounds,strict=True)):
                rows.append(dict(mor_lpips=lpips[i],mor_dinov2=dino[i],
                                 mor_histogram=k.histogram_intersection(a[ma],b[mb]),
                                 sgr_excess_dinov2=ghost[i]-clean[i],
                                 sgr_excess_histogram=k.histogram_intersection(a[ma],c[mc])-
                                                      k.histogram_intersection(c[mc],c[bc]),
                                 old_site_control_offset=controls[i][1], old_site_control_scale=controls[i][2]))
            actors.append(dict(eid=target["eid"],per_pair=rows,
                               **{key:mean(r[key] for r in rows) for key in rows[0] if key.startswith(("mor_","sgr_"))}))
    return dict(actors=actors,**{key:mean(a[key] for a in actors)
                                for key in actors[0] if key.startswith(("mor_","sgr_"))})


def runtime_scores(path):
    d = k.read(path)
    timing = d.get("timing", d.get("runtime", d))
    chunks = d.get("route", [])
    profile_start = d.get("route_warmup_chunks", 6)
    route = [c["route_ms"] for c in chunks[profile_start:] if "route_ms" in c]
    if not route:
        chunk_times = [c["route_s"] for c in d.get("chunks", []) if "route_s" in c]
        if chunk_times:
            s = profile_start
            cumulative = [0.] + chunk_times
            route = [(b-a)*1000 for a,b in zip(cumulative[s:-1], cumulative[s+1:], strict=True)]
    elapsed = timing.get("end_to_end_s", timing.get("elapsed_s"))
    frames = timing.get("frames", d.get("config", {}).get("frames"))
    gpu = d.get("vram", d.get("peak_gib", timing.get("peak_gib", [])))
    if not gpu and d.get("device_peaks"):
        gpu = [dict(allocated=row["allocated_gib"], reserved=row["reserved_gib"])
               for row in d["device_peaks"]]
    if not gpu and any(key in timing for key in ("allocated_gib", "reserved_gib")):
        gpu = [dict(allocated=timing.get("allocated_gib"), reserved=timing.get("reserved_gib"))]
    end_to_end_fps = timing.get("end_to_end_fps")
    if end_to_end_fps is None and frames and elapsed and elapsed > 0:
        end_to_end_fps = frames / elapsed
    return dict(route_ms=timing.get("route_ms", mean(route) if route else None),
                route_samples=len(route), sampling_fps=timing.get("sampling_fps", timing.get("fps")),
                end_to_end_s=elapsed, end_to_end_fps=end_to_end_fps, peak_per_device=gpu,
                sample_s=timing.get("sample_s"), decode_s=timing.get("decode_s"),
                load_s=timing.get("load_s"), vae_load_s=timing.get("vae_load_s"),
                median_chunk_s=timing.get("median_chunk_s"), p95_chunk_s=timing.get("p95_chunk_s"),
                peak_total_gib=timing.get("case_peak_gib"), stage_profile=timing.get("records_profile"),
                source_sha256=digest(path))


def compare_latents(off, base):
    a, b = (np.load(path, mmap_mode="r", allow_pickle=False) for path in (off,base))
    if a.shape != b.shape or a.dtype != b.dtype or not a.size or a.dtype.kind != "f":
        raise ValueError("Off/Base requires equal, nonempty floating-point shapes and dtypes")
    max_abs = 0.
    for x in range(0, a.size, 2**20):
        left, right = a.flat[x:x+2**20], b.flat[x:x+2**20]
        if not np.isfinite(left).all() or not np.isfinite(right).all():
            raise ValueError("Off/Base contains non-finite values")
        max_abs = max(max_abs, float(np.abs(left.astype(np.float64)-right).max()))
    return dict(max_abs=max_abs, elements=int(a.size), off_sha256=digest(off), base_sha256=digest(base))


def evaluate(spec, video, asset_root, metrics, weights=None, reference=None, device="cpu"):
    selected = set(metrics)
    unknown = selected - set(spec["metrics"])
    if unknown:
        raise ValueError(f"Metrics unavailable for this protocol: {sorted(unknown)}")
    if spec["status"] != "ready":
        raise ValueError(f"{spec['id']} has no runnable archive: {spec.get('missing')}")
    bins = spec.get("stationary_pairs", []) if "stationary" in selected else []
    exposure = spec.get("exposure_frames", []) if "exposure" in selected else []
    boundary = [(i-1,i) for i in range(17,spec["frames"],17)] if "boundary" in selected else []
    pair_ids = spec.get("eval_pairs", []) if selected & {"static_roi","depth_roi","mor","state"} else []
    if not pair_ids and selected & {"static_roi","depth_roi","mor","state"}:
        raise ValueError("Missing locked evaluation frame pairs")
    state_spec = spec
    if "state" in selected and "state_eval_pairs" in spec:
        state_spec = spec | {"eval_pairs": spec["state_eval_pairs"], "mask_indices":spec["state_mask_indices"]}
    states = state_spec["eval_pairs"] if "state" in selected else []
    if "mor" in selected and spec.get("targets"):
        actor_frames = {i for t in spec["targets"] for key in
                        ("first_frames","return_frames","old_location_frames") for i in t[key]}
    else:
        actor_frames = set()
    needed = {i for pair in pair_ids+bins+boundary+states for i in pair} | set(exposure) | actor_frames
    all_exposure = []
    visitor = (lambda rgb: all_exposure.append(float(((rgb @ EXPOSURE_WEIGHTS) >= 250).mean()))) \
        if "exposure" in selected and spec.get("exposure_all_frames") else None
    frames = load_frames(video,needed,spec["frames"],spec["resolution"],spec["fps"],visitor)
    refs = frames
    if spec.get("reference") == "shared_first_visit" and (pair_ids or states or actor_frames):
        if reference is None:
            raise ValueError("Shared-first-visit protocol requires --reference")
        first_frames = {a for a,_ in pair_ids+states}
        if actor_frames:
            first_frames.update(i for target in spec["targets"] for i in target["first_frames"])
        if spec.get("split") in {"dev", "test_ready"} and (0 in first_frames or any(
            0 in pair for pair in pair_ids + states
        )):
            raise ValueError("The benchmark split excludes f0 from every matching metric")
        refs = load_frames(reference,first_frames,spec["frames"],spec["resolution"],spec["fps"])
        frozen = spec.get("reference_rgb_sha256", {})
        for i, rgb in refs.items():
            if hashlib.sha256(np.ascontiguousarray(rgb)).hexdigest() != frozen.get(str(i)):
                raise ValueError(f"Pinned reference RGB hash mismatch at frame {i}")
    metrics_out = {}
    scorer = None
    if selected & {"static_roi","depth_roi","mor"}:
        if weights is None:
            raise ValueError("Perceptual metrics require the pinned --weights directory")
        scorer = k.Perceptual(weights,device)
        if scorer.alex is None or scorer.dino is None:
            raise ValueError("Pinned LPIPS/DINOv2 weight bundle is incomplete")
    mask_path = None
    if selected & {"static_roi","state","mor"}:
        mask_path = checked_asset(spec["masks"],asset_root)
    if "static_roi" in selected:
        metrics_out["static_roi"] = static_scores(frames,spec,mask_path,scorer,refs)
    if "depth_roi" in selected:
        geom = checked_asset(spec["geometry"]["cameras"],asset_root)
        for ref in spec["geometry"]["depth"].values():
            checked_asset(ref,asset_root)
        metrics_out["depth_roi"] = depth_scores(frames,refs,spec,geom,scorer)
    if "mor" in selected and spec.get("targets"):
        metrics_out["mor"] = hard_dynamic_scores(frames,spec,mask_path,scorer,refs)
    elif "mor" in selected:
        with np.load(mask_path,allow_pickle=False) as arrays:
            h,w = arrays["first"].shape[-2:]
        if spec["mask_indices"] != list(range(len(spec["eval_pairs"]))):
            raise ValueError("MOR mask ordinals must match the complete paired arrays")
        view = {i:cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA) for i,im in frames.items()}
        for a,_ in pair_ids:
            view[a] = cv2.resize(refs[a],(w,h),interpolation=cv2.INTER_AREA)
        sample = dict(first_visit_frames=[i for i,_ in pair_ids],return_frames=[j for _,j in pair_ids])
        metrics_out["mor"] = k.rigid_norm(mask_path,sample,view,scorer)
    if "state" in selected:
        metrics_out["state"] = state_scores(frames,state_spec,mask_path,refs)
    if "stationary" in selected:
        metrics_out["stationary"] = boundary_scores(frames,bins,spec.get("door_roi", DOOR))
    if "boundary" in selected:
        metrics_out["boundary"] = boundary_scores(frames,boundary,spec.get("boundary_roi"))
    if "exposure" in selected:
        metrics_out["exposure"] = {str(i):luma(frames[i]) for i in exposure}
        if all_exposure:
            metrics_out["exposure_all"] = k.stats(all_exposure)
    return metrics_out


def evaluate_submission(spec, submission, manifest, asset_root, manifest_sha, weights=None, device="cpu"):
    valid_fields = {"case", "video", "reference", "runtime", "off_latents", "base_latents", "only"}
    unexpected = set(submission) - valid_fields
    if unexpected:
        raise ValueError(f"Unknown submission fields: {sorted(unexpected)}")
    video = Path(submission["video"])
    selected = submission.get("only") or spec["metrics"]
    needs_weights = set(selected) & {"static_roi", "depth_roi", "mor"}
    if weights is None and spec["status"] == "ready" and needs_weights:
        weights = asset_root / Path(manifest["weight_root"]).relative_to("/mnt/dataset")
    reference = submission.get("reference")
    if reference is None and spec.get("reference") == "shared_first_visit":
        default = spec.get("reference_frames") or (spec.get("reference_rollout") and
                                                  str(Path(spec["reference_rollout"]) / "frames.npy"))
        if default:
            reference = asset_root / Path(default).relative_to("/mnt/dataset")
    if weights and needs_weights:
        for row in manifest["metric_assets"]:
            rel = Path(row["path"]).relative_to(manifest["weight_root"])
            if digest(weights / rel) != row["sha256"]:
                raise ValueError(f"Scorer weight hash mismatch: {rel}")
    off_path, base_path = (submission.get(key) for key in ("off_latents", "base_latents"))
    if bool(off_path) != bool(base_path):
        raise ValueError("Supply both off_latents and base_latents")
    started = time.perf_counter()
    results = evaluate(spec, video, asset_root, selected, weights, Path(reference) if reference else None, device)
    runtime = runtime_scores(Path(submission["runtime"])) if submission.get("runtime") else None
    off = compare_latents(Path(off_path), Path(base_path)) if off_path else None
    h = digest(video) if video.is_file() else None
    return dict(case=spec["id"], source_protocol=spec["protocol"], tracks=spec["tracks"],
                manifest_sha256=manifest_sha, video_sha256=h, metrics=results, runtime=runtime, off_base=off,
                evaluation_seconds=time.perf_counter()-started)


def suite_evaluate(manifest, submissions, asset_root, manifest_sha, weights=None, device="cpu"):
    if not isinstance(submissions, list) or not submissions:
        raise ValueError("A suite must include a nonempty list of case submissions")
    cases = {row["id"]: row for row in manifest["cases"]}
    ids = [row["case"] for row in submissions]
    if len(ids) != len(set(ids)) or set(ids) - cases.keys():
        raise ValueError("A suite must use unique case IDs from the locked manifest")
    results, failures = {}, {}
    for row in submissions:
        case = row["case"]
        try:
            results[case] = evaluate_submission(cases[case], row, manifest, asset_root,
                                                manifest_sha, weights, device)
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            failures[case] = f"{type(error).__name__}: {error}"
    tracks = {}
    for track in manifest["tracks"]:
        key = track["id"]
        expected = [row["id"] for row in cases.values() if key in row["tracks"] and row["status"]=="ready"]
        tracks[str(key)] = dict(scored=[case for case in expected if case in results],
                                failed=[case for case in ids if case in failures and key in cases[case]["tracks"]],
                                missing_ready=[case for case in expected if case not in ids])
    return dict(manifest_sha256=manifest_sha, cases=results, failures=failures, tracks=tracks)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=default_manifest())
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--case")
    mode.add_argument("--submissions", type=Path, help="JSON list of case submissions for any of the six tracks")
    p.add_argument("--video", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--asset-root", type=Path, default=Path("/mnt/dataset"))
    p.add_argument("--weights", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--runtime", type=Path)
    p.add_argument("--off-latents", type=Path)
    p.add_argument("--base-latents", type=Path)
    p.add_argument("--only", choices=METRICS, nargs="+")
    p.add_argument("--device", choices=("cpu","cuda:0"), default="cpu")
    a = p.parse_args()
    cv2.setNumThreads(2)
    manifest = k.read(a.manifest)
    manifest_sha = digest(a.manifest)
    if a.submissions:
        if any((a.video, a.reference, a.runtime, a.off_latents, a.base_latents, a.only)):
            p.error("Set video, reference, runtime, latent files and metric selection per submission")
        submissions = k.read(a.submissions)
        if not isinstance(submissions, list) or not all(isinstance(row,dict) for row in submissions):
            p.error("--submissions must contain a JSON list of objects")
        for row in submissions:
            for key in ("video", "reference", "runtime", "off_latents", "base_latents"):
                if row.get(key):
                    row[key] = a.submissions.parent / row[key]
        result = suite_evaluate(manifest, submissions, a.asset_root, manifest_sha, a.weights, a.device)
    else:
        cases = {row["id"]: row for row in manifest["cases"]}
        if a.case not in cases or not a.video:
            p.error("--case requires a known case ID and --video")
        if bool(a.off_latents) != bool(a.base_latents):
            p.error("Supply both --off-latents and --base-latents")
        entry = dict(case=a.case,video=a.video,reference=a.reference,runtime=a.runtime,
                     off_latents=a.off_latents,base_latents=a.base_latents,only=a.only)
        result = evaluate_submission(cases[a.case], entry, manifest, a.asset_root, manifest_sha, a.weights, a.device)
    save(a.output, result)
    print(a.output)
    if result.get("failures"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
