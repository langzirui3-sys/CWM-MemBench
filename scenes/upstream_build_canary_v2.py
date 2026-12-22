"""Extend the frozen Canary v1 manifest with deterministic Open CWM scenes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from build_canary import (FPS, CHUNK, FIRST, TARGET_SIZE, Scene, initial_state, rgb_anchor,
                          ease, visit_pose)
from compiler.geometry import GeometryWriter, instance_registry
from compiler.render import Camera, render, render_frame
from compiler.writer import write_frame


@dataclass(frozen=True)
class Spec:
    cid: str
    seed: int
    seconds: int
    returns: tuple[int, ...]
    environment: str
    kind: str = "scenery"
    source_x: float = 0.3
    move_dx: float = 0
    move_dz: float = 0
    yaw: float = 0
    new_size: tuple[float, ...] = ()


NEW = (
    Spec("static_05", 1101, 30, (28,), "a sunlit warehouse forecourt"),
    Spec("static_06", 1102, 60, (56,), "a canal walk beside a stone terrace", "vehicle"),
    Spec("static_07", 1103, 60, (56,), "a paved garden approach", "vegetation"),
    Spec("static_08", 1104, 60, (56,), "a gravel civic courtyard"),
    Spec("static_09", 1105, 120, (118,), "a broad railway forecourt", "vehicle"),
    Spec("static_10", 1106, 120, (118,), "a dry waterfront promenade"),
    Spec("static_11", 1107, 90, (26, 54, 86), "a quiet square beside a market hall", "vehicle"),
    Spec("static_12", 1108, 90, (27, 57, 88), "a garden path facing a walled terrace", "vegetation"),
    Spec("rigid_03", 1201, 30, (28,), "a loading yard", "vehicle", -1.55, 3.1, .0, 15),
    Spec("rigid_04", 1202, 30, (28,), "a community center drive", "vehicle", 1.80, -3.7, .35, -55),
    Spec("rigid_05", 1203, 30, (28,), "a brick service lane", "scenery", -1.75, 3.9, .5, 72),
    Spec("rigid_06", 1204, 30, (28,), "a concrete depot", "scenery", 1.55, -3.2, -.25, -38),
    Spec("rigid_07", 1205, 30, (28,), "a station plaza", "vehicle", -1.85, 4.0, .65, 115),
    Spec("rigid_08", 1206, 30, (28,), "a stone avenue", "scenery", 1.70, -3.5, .22, -108),
    Spec("state_01", 1301, 30, (28,), "an enclosed storage square", new_size=(2.65, 2.15, 1.25)),
    Spec("state_02", 1302, 30, (28,), "a sunlit parking court", "vehicle", new_size=(1.20, 1.15, .95)),
    Spec("state_03", 1303, 30, (28,), "a shaded pedestrian plaza", new_size=(2.52, 1.15, 1.20)),
    Spec("state_04", 1304, 30, (28,), "a canal-side garden", "vegetation", new_size=(1.35, 2.75, 1.30)),
)


def camera_at(frame, scene, returns):
    """Exact repeat of the 24 reference poses per revisit."""
    t = frame / FPS
    away = np.array([0., -1.47, -.2])
    front, _ = visit_pose(0)
    visits = (5, *returns)
    previous = max((s for s in visits if s <= t), default=None)
    following = next((s for s in visits if s > t), None)
    if previous is not None and t < previous + 1:
        pos, yaw = visit_pose((frame - previous * FPS) / FPS)
    elif previous is not None and following is None:
        pos, yaw = front, 0
    elif following is not None and following - t <= (3 if previous is None else 2):
        f = ease((t - following + (3 if previous is None else 2)) / (3 if previous is None else 2))
        pos, yaw = (1 - f) * away + f * front, (1 - f) * scene.look
    elif previous is not None and t < previous + 4:
        f = ease((t - previous - 1) / 3)
        pos, yaw = (1 - f) * front + f * away, f * scene.look
    elif previous is None:
        pos, yaw = away, scene.look
    else:
        # Slow change is quantized to half-second camera beats to avoid thousands of equivalent rasterizations.
        q = (math.floor(t * 2) / 2 - previous - 4) / (following - previous - 6)
        pos = away + np.array([.6 * np.sin(2 * np.pi * q), 0., -1.1 * np.sin(np.pi * q)])
        yaw = scene.look + 9 * np.sin(2 * np.pi * q)
    return Camera(scene.focal, pos, -8.0, float(yaw))


def build(spec, root):
    os.environ["CWM_SOLID_VEHICLES"] = "1"
    from world.compile import PrimitiveCache

    final = root / spec.cid
    if (final/"case.json").exists():
        return json.loads((final/"case.json").read_text())
    case = root / f".{spec.cid}.building"
    case.mkdir(parents=True, exist_ok=True)
    scene = Scene(spec.cid, spec.environment, spec.seed, 200 + spec.seed % 17, 1.8, 1.72, 176 + spec.seed % 13,
                  spec.environment, spec.seconds)
    state,target = initial_state(scene)
    target.kind = spec.kind
    target.position = [spec.source_x, 0., 4.6]
    target.size = [2., 1.9, 1.25] if spec.kind == "vegetation" else [1.8, 1.72, 1.22]
    old_pos = np.array(target.position)
    old_size = tuple(target.size)
    new_pos = old_pos + [spec.move_dx, 0, spec.move_dz]
    rigid = bool(spec.move_dx)
    changed = bool(spec.new_size)
    event = 14 * FPS
    registry = instance_registry(state.entities)
    eid = registry[target.eid]
    nframes, chunks = spec.seconds*FPS, math.ceil(spec.seconds*FPS/CHUNK)
    cycle_frames = [list(range(t*FPS,(t+1)*FPS)) for t in spec.returns]
    pairs = {n:(cycle,k) for cycle,frames in enumerate(cycle_frames) for k,n in enumerate(frames)}
    absences = [(9*FPS,(spec.returns[0]-2)*FPS), *[
        ((a+4)*FPS,(b-2)*FPS) for a,b in zip(spec.returns,spec.returns[1:])]]
    cache = PrimitiveCache()
    first_render = []
    returns = [[] for _ in spec.returns]
    seen = []
    previous_key = previous_ix = None
    with GeometryWriter(case, registry, TARGET_SIZE) as geometry:
        for index in range(chunks * CHUNK):
            frame = min(index, nframes-1)
            factor = ease((frame-event)/FPS) if rigid else 0
            target.position = (old_pos + factor*(new_pos-old_pos)).tolist()
            target.heading_deg = spec.yaw*factor
            target.size = list(spec.new_size if changed and frame >= event else old_size)
            cam = camera_at(frame,scene,spec.returns)
            geometry.append(index,state,cam)
            if (index==0 or any(a<=index<b for a,b in absences)):
                center=np.array(target.position)-[0,target.size[1]/2,0]
                assert (cam.basis()[2]@(center-cam.position)+np.linalg.norm(target.size)/2)<0, (spec.cid,index)
            key=(tuple(cam.position),cam.yaw_deg,tuple(target.position),target.heading_deg,tuple(target.size))
            maps_directory = case/"conditions"
            if key != previous_key:
                primitives = cache.build(state)
                maps = render_frame(cam,primitives,instance_ids=registry)
                write_frame(maps_directory,index,*maps)
                previous_ix = index
                previous_key = key
            else:
                for ext in ("depth.f32","semantic_id.png","instance_id.u16"):
                    dest=maps_directory/f"{index:06d}.{ext}"
                    dest.unlink(missing_ok=True)
                    os.link(maps_directory/f"{previous_ix:06d}.{ext}",dest)
            seen.append(int((maps[2]==eid).sum()))
            if index==0 or index in FIRST or index in pairs:
                depth, sem, ids = render(cam,cache.build(state),width=640,height=352,instance_ids=registry)
                if index==0:
                    assert not (ids==eid).any(), spec.cid
                    Image.fromarray(rgb_anchor(depth,sem)).save(case/"first_frame.png")
                elif index in FIRST:
                    first_render.append((depth,sem,ids))
                else:
                    cycle,k=pairs[index]
                    assert all(geometry.cameras[FIRST[k]][field]==geometry.cameras[index][field] for field in ("R","C","K"))
                    returns[cycle].append((depth,sem,ids))
    assert not seen[0] and all(not any(seen[a:b]) for a,b in absences), spec.cid
    first_mask = np.stack([i==eid for _,_,i in first_render])
    masks = np.stack([[i==eid for _,_,i in cycle] for cycle in returns])
    assert masks.shape==(len(spec.returns),24,352,640),spec.cid
    assert min(first_mask.mean((1,2)).min(),masks.mean((2,3)).min())>=.03, spec.cid
    payload = dict(first=first_mask, **{"return":masks[0]}, cycles=masks)
    if rigid:
        assert not np.any(first_mask&masks[0]),spec.cid
        for (db,_,_), (da,_,_), old in zip(returns[0],first_render,first_mask):
            assert np.all((db[old]==0)|(db[old]+1e-5>=da[old])), spec.cid
        payload["old_location"]=first_mask
    elif changed:
        payload["changed"]=first_mask ^ masks[0]
        payload["context"]=np.stack([
            (ia==ib)&(sa==sb)&(np.abs(da-db)<1e-4)&~ma&~mb
            for (da,sa,ia),(db,sb,ib),ma,mb in zip(first_render,returns[0],first_mask,masks[0])])
        assert payload["changed"].sum((1,2)).min()>500 and payload["context"].mean()>.65,spec.cid
    else:
        assert (masks==first_mask).all(),spec.cid
    np.savez_compressed(case/"matched_masks.npz",**payload)
    (case/"prompts").mkdir(exist_ok=True)
    (case/"prompts/000.txt").write_text(f"Appearance and scene: A clean flat-shaded game scene at {spec.environment}. "
                                      "The opening shot faces a figure in red with simple stable surfaces. "
                                      "The camera is at human height with a wide horizontal view.\n")
    versions={}
    for line in (case/"entities.jsonl").open():
        row=json.loads(line)
        for ent in row["entities"]:
            d=versions.setdefault(ent["eid"],{})
            d.setdefault(ent["state_ver"],row["frame"])
    assert all(len(v)==1 for k,v in versions.items() if k!=eid)
    if changed:
        assert versions[eid]=={0:0,1:event}, (spec.cid,versions[eid])
    kind = "state" if changed else "rigid" if rigid else "multi" if len(spec.returns)>1 else "static"
    data=dict(case_id=spec.cid,scene=spec.environment,seed=spec.seed,fps=FPS,target_eid=eid,target_kind=spec.kind,
              rigid_motion=rigid,state_change=changed,case_type=kind,target_size=list(TARGET_SIZE),frames=nframes,
              chunks=chunks,conditioning_frames=chunks*CHUNK,first_visit_frames=list(FIRST),return_frames=cycle_frames[0],
              revisit_cycles=cycle_frames,absence_frame_range=list(absences[0]),
              absence_seconds=(absences[0][1]-absences[0][0])/FPS,absence_intervals=absences,
              old_loc_mask_file="matched_masks.npz",old_loc_mask_frames=cycle_frames[0] if rigid else [],
              offscreen_motion_frames=list(range(event,event+FPS+1)) if rigid else [],
              opening_target_pixels=0,absence_target_pixels_max=0,visibility_verified=True,exact_camera_matches=24,
              anchor_sha256=hashlib.sha256((case/"first_frame.png").read_bytes()).hexdigest())
    if rigid:
        assert all(not seen[i] for i in data["offscreen_motion_frames"])
        data.update(translation_m=list(new_pos-old_pos),yaw_delta_deg=spec.yaw)
    if changed:
        assert seen[event]==0 and absences[0][0]<=event<absences[0][1]
        data.update(change_frame=event,state_versions=versions[eid],old_size_m=old_size,new_size_m=spec.new_size,
                    stable_context_fraction=float(payload["context"].mean()))
    (case/"case.json").write_text(json.dumps(data,indent=2)+"\n")
    case.rename(final)
    print(f"{spec.cid}: {kind}, {chunks} chunks, matched returns {spec.returns}",flush=True)
    return data


def heldout():
    environments=("a shaded marine quay","a depot by a garden","a narrow canal approach","a raised terrace surrounding a plaza",
                  "a station yard","a paved campus entrance","a courtyard bounded by towers","a forest-edge clearing",
                  "a lake-side plaza","a concrete loading court")
    return tuple(Spec(f"loop_{i+1:02}",3500 if i == 0 else 3100+i*17,30,(28,),environments[i//2],
                      ("scenery","vehicle","vegetation")[i%3],(i%4-1.5)*.53)
                 for i in range(20))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--workers",type=int,default=7)
    parser.add_argument("--heldout",action="store_true")
    parser.add_argument("--single")
    a=parser.parse_args()
    all_new=heldout() if a.heldout else NEW
    if a.single:
        build(next(s for s in all_new if s.cid==a.single),a.output)
        return
    source=a.source.resolve()
    manifest=source/"canary_manifest.json"
    original=json.loads(manifest.read_text())["cases"]
    sha=hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert sha=="982cd86abdf6d6e4ae234216b86a1204982e644d0d71c166bef2bd21199915c4"
    a.output.mkdir(parents=True,exist_ok=True)
    v1=[] if a.heldout else original
    for case in v1:
        dst=a.output/case["case_id"]
        expected=source/case["case_id"]
        if not dst.is_symlink():
            dst.symlink_to(expected,target_is_directory=True)
        assert dst.resolve()==expected
    logs=a.output/"render_logs"
    logs.mkdir(exist_ok=True)
    def bounded(spec):
        cmd=[sys.executable,str(Path(__file__).resolve()),str(source),str(a.output),"--single",spec.cid]
        if a.heldout:
            cmd.append("--heldout")
        log=logs/f"{spec.cid}.log"
        try:
            with log.open("a") as stream:
                subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,timeout=1800,check=True)
            return json.loads((a.output/spec.cid/"case.json").read_text()),None
        except Exception as error:
            return None,dict(case_id=spec.cid,error=f"{type(error).__name__}: {error}",log=str(log))
    pending=sorted(all_new,key=lambda s:(-s.seconds,s.cid))
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        rows=list(pool.map(bounded,pending))
    added=sorted([row for row,_ in rows if row],key=lambda x:x["case_id"])
    failures=[err for _,err in rows if err]
    cases=v1+added
    assert len(cases)==len({r["seed"] for r in cases})
    assert not {r["seed"] for r in original}&{r["seed"] for r in added}
    counts={"static_30s":4,"static_60s":4,"static_120s":2,"multi_revisit":2,"rigid_motion":8,"state_change":4}
    result=dict(version=2,v1_manifest_sha256=sha,
                protocol="held-out Open CWM synthetic loop closure" if a.heldout else "canary_v2",
                planned_cases=20 if a.heldout else 24,composition=None if a.heldout else counts,
                construction_failures=failures,cases=cases)
    temp=a.output/".canary_manifest.json.tmp"
    temp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    temp.replace(a.output/"canary_manifest.json")
    print(f"Verified {len(cases)}/{result['planned_cases']} cases",flush=True)

if __name__=="__main__":
    main()
