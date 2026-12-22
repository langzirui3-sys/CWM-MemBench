"""Verify the Phase 1 scene split and pin the exact read-only inputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

BASE_SHA = "cbe742c4a7f1dc2583b32af62ac8134b1de286991a57002fd98b4526e4076a2c"
ROUTER_SHA = "48b752a135d5046a2635d7d17948579e40775c23c571ce92caf550bc9f53e2a5"
STAGE2_SHA = "235d67076175f4572f5dae325a7d413600e64b61a353207b682ad0833767b6cd"
SCENES = ("Rome", "ArchVizTinyHouseDay", "ModularNeighborhoodIntExt", "SeasideTown")
PACKAGE_ROOTS = ("inputs/tartan_aaa", "results/icml_tartan_fresh_smooth/gimbal_inputs")
RUN_ROOTS = ("results/icml_tartan_aaa_showcase", "results/icml_tartan_fresh_smooth")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".next")
    pending.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    pending.replace(path)


def scene_key(value):
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def corpus_scenes(manifest):
    sources = {}
    for name, expected in (("train", 3000), ("validation", 96)):
        rows = manifest[name]
        if len(rows) != expected:
            raise ValueError(f"{name}: expected {expected} rows, found {len(rows)}")
        scenes = set()
        for row in rows:
            scene = row["scene"]
            fields = scene.strip("/").split("/")
            seq = row["sequence"].strip("/").split("/")
            if len(fields) != 2 or seq[:3] != ["sequences", *fields]:
                raise ValueError(f"Could not bind the scene for {row['episode_id']}")
            scenes.add(scene)
        sources[name] = sorted(scenes)
    episodes = {row["sequence"] for key in sources for row in manifest[key]}
    for kind in ("visuals", "contexts"):
        for info in manifest[kind].values():
            if info["sequence"] not in episodes:
                raise ValueError(f"Unresolved {kind} cache lineage: {info['sequence']}")
    return sources


def lock_file(path, expected=None):
    actual = sha(path)
    if expected is not None and actual != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return dict(path=str(path), sha256=actual, bytes=path.stat().st_size)


def lock_weights(root, ema):
    qsa = root / "solar_qsa_v2/room-stage2-resume-r1"
    selected_file = qsa / "stage2/selected.json"
    selected = read(selected_file)
    if (selected["step"], selected["sha256"]) != (300, STAGE2_SHA):
        raise ValueError("SG-Router stage 2 selection is no longer the locked @300 EMA")
    return {
        "base_ema": lock_file(ema, BASE_SHA),
        "sg_router": lock_file(qsa / "sg_router.safetensors", ROUTER_SHA),
        "sg_ema": lock_file(Path(selected["path"]), STAGE2_SHA),
        "sg_selection": lock_file(selected_file),
    }


def asset_paths(root, name):
    for packages, runs in zip(PACKAGE_ROOTS, RUN_ROOTS, strict=True):
        package = root / packages / name
        archived = root / runs / name
        encoded = archived / "encoded" / f"{name}_showcase"
        if (package / "conditioned/READY.json").is_file() and (encoded / "encoded.safetensors").is_file():
            return package, archived, encoded
    raise FileNotFoundError(f"No complete archived package and encoding for {name}")


def inspect_case(root, name, corpus):
    # Name-based identity deliberately ignores the dataset family. TartanGround
    # and TartanAir releases can use the same Unreal environment.
    collisions = {split: [p for p in paths if scene_key(p.split("/")[-1]) == scene_key(name)]
                  for split, paths in corpus.items()}
    if any(collisions.values()):
        return dict(status="excluded_seen_scene", scene_matches=collisions)
    raw, archive, encoded = asset_paths(root, name)
    package = raw / "conditioned"
    manifest = read(raw / "RAW_READY.json")
    spec = read(package / "READY.json")
    urls = manifest["source_urls"]
    camera_label = manifest.get("native_camera")
    if camera_label is None and urls and all(urlsplit(url).path.endswith("_lcam_front.zip") for url in urls):
        camera_label = "lcam_front"
    if (manifest["scene"], manifest["version"], camera_label, manifest["trajectory"]) != (
        name, 2, "lcam_front", spec["trajectory"],
    ) or not urls or any(f"/tartanair_v2/{name}/" not in urlsplit(url).path for url in urls):
        raise ValueError("The raw and conditioned source identities differ")
    camera = package / "cameras.json"
    geo = read(camera)
    if geo["target_size"] != [832, 480] or spec["control_anchor_steps"] != 0:
        raise ValueError("The paired protocol requires a native anchor and 832×480")
    frames = geo["frames"]
    if len(frames) != spec["encoded_frames"] or [f["frame"] for f in frames] != list(range(len(frames))):
        raise ValueError("Encoded camera timeline is incomplete")
    native_ids = sorted({f["native_frame"] for f in frames})
    if not set(native_ids) <= set(manifest["frames"]):
        raise ValueError("At least one encoded frame lacks native TartanAir provenance")
    pairs = []
    for a, b in spec["pairs"]:
        if a == 0:
            continue
        if not (0 < a < b < spec["presentation_frames"]) or any(
            frames[a][key] != frames[b][key] for key in ("native_frame", "C", "R", "K")
        ) or (b - 5) // 17 - (a - 5) // 17 <= 6:
            raise ValueError(f"Invalid locked non-anchor revisit {a}→{b}")
        pairs.append([a, b])
    if len(pairs) < 2:
        raise ValueError("Fewer than two locked non-anchor revisits")
    pins = {
        key: lock_file(package / filename, spec[digest_field])
        for key, filename, digest_field in (
            ("anchor", "anchor.png", "anchor_sha256"),
            ("prompt", "prompt.txt", "prompt_sha256"),
            ("cameras", "cameras.json", "geometry_sha256"),
            ("structure", "structure.mkv", "structure_sha256"),
        )
    }
    bare = read(archive / "rollouts/bare/rollout.json")
    if bare["status"] != "passed" or bare["config"]["frames"] != spec["presentation_frames"]:
        raise ValueError("Encoded provenance is missing a completed Bare generation receipt")
    pins["encoded"] = lock_file(encoded / "encoded.safetensors", bare["config"]["encoded_sha256"])
    pins["raw_manifest"] = lock_file(raw / "RAW_READY.json")
    pins["conditioning_manifest"] = lock_file(package / "READY.json")
    return dict(status="lineage_passed", scene_matches=collisions, train_frame_overlap=0, val_frame_overlap=0,
                source_id=f"tartanair2/{name}/Data_easy/{manifest['trajectory']}/lcam_front",
                official_source_urls=manifest["source_urls"], raw=str(raw), package=str(package),
                input_assets=pins, encoded=str(encoded), known_bare=str(archive / "rollouts/bare"),
                native_frame_indices=native_ids, output_frames=spec["presentation_frames"],
                encoded_frames=spec["encoded_frames"], pairs=pairs,
                conditioned_motion="rotation_stabilized" if "stabilization" in spec else "native")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("/mnt/dataset"))
    parser.add_argument("--ema", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.dataset
    manifest = root / "solar_qsa_cache/manifest.json"
    data = read(manifest)
    corpus = corpus_scenes(data)
    results = dict(status="preflight", qsa_manifest=lock_file(manifest),
                   qsa_counts={name: len(data[name]) for name in corpus}, known_scenes=corpus,
                   audit_scope="World identity compared across dataset aliases before native frame-set intersection",
                   scene_packages={}, weights={})
    with ThreadPoolExecutor(max_workers=2) as pool:
        weights = pool.submit(lock_weights, root, args.ema)
        for name in SCENES:
            try:
                row = inspect_case(root, name, corpus)
            except (OSError, KeyError, ValueError) as error:
                row = dict(status="skipped_asset", reason=f"{type(error).__name__}: {error}")
            results["scene_packages"][name] = row
            print(f"LINEAGE_{row['status'].upper()} {name} {row.get('source_id', row.get('reason', ''))}", flush=True)
            write(args.output, results)
        results["weights"] = weights.result()
    results["eligible_source_scenes"] = sum(r["status"] == "lineage_passed" for r in results["scene_packages"].values())
    results["status"] = "passed" if results["eligible_source_scenes"] == len(SCENES) else "partial"
    write(args.output, results)
    print(f"LINEAGE_PREFLIGHT_READY {results['eligible_source_scenes']}/{len(SCENES)}", flush=True)


if __name__ == "__main__":
    main()
