"""Build protocol-scoped CWM-MemBench tables from accepted archives."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
M15 = "stage_m15_finalization"
M16 = "stage_m16_ceiling"
SOLAR = "icml_overnight_final"
RETRIEVAL = "icml_retrieval_benchmark"
TARTAN = ("icml_tartan_aaa_showcase","icml_tartan_fresh_smooth")
CORE = {"M2":"Bare","B-CTL":"Closing-the-Loop","B-3DWarp":"Explicit 3D Warp",
        "B-CompKV":"Compressed KV","S1-SolarWM":"S1-SolarWM","v4":"ProxyMem"}
RETRIEVAL_METHODS = {"pose":"Pose-FOV","visual":"Pure-Visual","hybrid":"Hybrid-GeoVis",
                     "micro":"MicroBlock-2×2","coarse":"Coarse-3D"}
METHODS = [*CORE.values(), "Shared-LoRA", *[x for x in RETRIEVAL_METHODS.values() if x!="Coarse-3D"],
           "M16 short-window Oracle"]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def source(name):
    path=ROOT/name/"metrics.json"
    return dict(path=str(path.relative_to(ROOT.parent)),sha256=sha(path))


def tab(headers, rows):
    return "\n".join(["| "+" | ".join(headers)+" |","|"+"|".join(["---"]*len(headers))+"|",
                      *["| "+" | ".join(str(x) for x in row)+" |" for row in rows]])


def report_vbench():
    path=HERE/"vbench_results.json"
    if not path.is_file():
        return dict(status="pending",cohorts={},source=None)
    d=read(path)
    cohorts={}
    clips={a["id"]:a for a in d["clips"] if a["status"]=="staged"}
    for name in ("Solar","Tartan"):
        matches=defaultdict(dict)
        for a in clips.values():
            if a["cohort"]==name:
                matches[(a["scene"],a["seed"])][a["method"]]=a["id"]
        groups={}
        for key in d["dimensions"]:
            metric=d["scoring"].get(key)
            if not metric or metric.get("exit_code")!=0:
                continue
            scored=metric["results"]
            scale=.01 if key=="imaging_quality" else 1.
            complete=[]
            for (scene,seed),ids in sorted(matches.items()):
                if not all(ids.get(method) in scored for method in ("Bare","ProxyMem")):
                    continue
                left,right=(ids[method] for method in ("Bare","ProxyMem"))
                assert all(clips[left][key]==clips[right][key] for key in ("frames","resolution","fps","encoded_sha256"))
                before,after=scored[left]*scale,scored[right]*scale
                complete.append(dict(scene=scene,seed=seed,bare=before,proxymem=after,delta=after-before))
            if not complete:
                continue
            per_scene=defaultdict(list)
            for r in complete:
                per_scene[r["scene"]].append(r)
            sums=np.asarray([mean(x["delta"] for x in rows) for rows in per_scene.values()])
            rng=np.random.default_rng(20261214)
            sims=rng.choice(sums,size=(10000,len(sums)),replace=True).mean(axis=1)
            groups[key]=dict(bare=mean(mean(r["bare"] for r in rs) for rs in per_scene.values()),
                             proxymem=mean(mean(r["proxymem"] for r in rs) for rs in per_scene.values()),
                             delta=float(sums.mean()),bootstrap_95_ci=list(np.quantile(sims,[.025,.975])),
                             seed_scene_pairs=len(complete),scenes=len(per_scene),pairs=complete)
        cohorts[name]=dict(expected_pairs=15 if name=="Solar" else 6,dimensions=groups)
    return dict(status="partial" if any(len(x["dimensions"])<5 for x in cohorts.values()) else "computed_for_accessible_cohorts",
                source=dict(path=path.name,sha256=sha(path)),commit=d["commit"],
                protocol=d["protocol"],cohorts=cohorts,
                streaming_cwm=dict(status="unavailable",reason="M15 six-paradigm score receipts are available. Representative raw clips are absent from accessible archives."),
                wandb=d["wandb"],bounded_smoke={k:v.get("profile") for k,v in d["smoke"].items()},
                full_profile={k:v.get("profile") for k,v in d["scoring"].items()})


def main():
    manifest=read(HERE/"cwm_membench_manifest.json")
    a=read(ROOT/M15/"metrics.json")
    b=read(ROOT/M16/"metrics.json")
    solar=read(ROOT/SOLAR/"metrics.json")
    retrieval=read(ROOT/RETRIEVAL/"metrics.json")
    main_receipts=a["six_paradigms"]
    assert len(main_receipts["cells"])==288 and not main_receipts["missing"]
    m15core={group:{CORE[k]:v for k,v in arms.items()}
             for group,arms in main_receipts["groups"].items()}
    full= {group:{CORE.get(k,k):v for k,v in arms.items()} for group,arms in a["benchmark"]["aggregate"].items()}
    retr=[]
    primary={"office_01","atrium","static_04_degraded_geo"}
    for row in retrieval["cases"]:
        pairs = {tuple((p["first"],p["return_frame"])) for p in next(iter(row["arms"].values()))["pairs"] if p["first"]>0}
        entry=dict(scene=row["name"],encoded_sha256=row["encoded_sha256"],degraded=row["degraded"],arms={})
        for key,arm in row["arms"].items():
            strict=[p for p in arm["pairs"] if (p["first"],p["return_frame"]) in pairs]
            assert {(p["first"],p["return_frame"]) for p in strict} == pairs
            entry["arms"][RETRIEVAL_METHODS[key]]=dict(
                strict_pairs=len(strict),roi_lpips=mean(p["lpips"] for p in strict),
                roi_dinov2=mean(p["dino"] for p in strict),psnr_db=mean(p["psnr"] for p in strict),
                route_ms=arm["route_ms"],sampling_fps=arm["fps"],peak_allocated_gib=arm["vr_peak"],
                legacy_roi_lpips=arm["roi_lpips"],prefix_max_abs=arm["prefix_max_abs"])
        retr.append(entry)
    retr_common={name:{k:mean(r["arms"][name][k] for r in retr if r["scene"] in primary)
                       for k in ("roi_lpips","roi_dinov2","psnr_db","route_ms","sampling_fps","peak_allocated_gib")}
                 for name in RETRIEVAL_METHODS.values()}
    view=dict()
    all_tartan=[]
    for family in TARTAN:
        for r in read(ROOT/family/"metrics.json")["scenes"]:
            all_tartan.append(dict(protocol=family,scene=r["scene"],trajectory=r["inputs"]["trajectory"],
                                   sha256=r["encoded_sha256"],pairs=r["metrics_protocol"]["primary_pairs"],
                                   methods={name:{k:r["scores"][key][k] for k in ("roi_lpips","psnr_db","dinov2")}
                                            for key,name in (("bare","Bare"),("proxymem","ProxyMem"))}))
    for name in ("Bare","ProxyMem"):
        view[name]={k:mean(r["methods"][name][k] for r in all_tartan) for k in ("roi_lpips","psnr_db","dinov2")}
    vkitti={}
    for k,name in CORE.items():
        cells=[main_receipts["cells"][f"{k}/vkitti_vehicle_01/{s}"]["scores"] for s in range(3)]
        vkitti[name]={m:dict(mean=mean(r[m] for r in cells),std=stdev(r[m] for r in cells)) for m in cells[0]}
    shared={n:dict(config=r["config"],shared=r["metrics"]["shared_off"],isolated=r["metrics"]["memory_only_off"],
                   generated_latent_elements=r["generated_latent_elements"])
            for n,r in solar["pack3"]["audits"].items()}
    noise=[]
    for r in a["fresh"].values():
        if r["status"]=="passed" and r["arm"].startswith(("B1_","B2_")):
            noise.append(dict(scene=r["case_id"],arm=r["arm"],scores=r["scores"],sampling_fps=r["runtime"].get("fps")))
    ceiling={n:dict(family=r["metric_family"],m2=r["scores"]["m2"],proxymem=r["scores"]["v4"],
                    short_window=r["scores"]["short_window"],closure=r["recoverable_gap_fraction"])
             for n,r in b["calibration"].items()}
    plaza=solar["pack2"]["plaza"]
    assert len(all_tartan)==18 and len({r["scene"] for r in all_tartan})==16
    data=dict(benchmark="CWM-MemBench",method_catalog=METHODS,baseline_count=10,
              coverage={str(t["id"]):dict(ready=t["ready"],historical_only=t["historical_only"]) for t in manifest["tracks"]},
              aggregation="Rank within matched protocol cohorts. Null represents unavailable incompatible coverage.",
              receipts={name:source(name) for name in (M15,M16,SOLAR,RETRIEVAL,*TARTAN)},
              main_streaming= m15core,main_streaming_cells= main_receipts["cells"],
              full_streaming_tracks=full,full_streaming_cases=a["benchmark"]["by_case"],
              stress=dict(readout_comparison=retr,common_cases=sorted(primary),matched_macro=retr_common,perturbations=noise),
              stationary_solar_three_seed=plaza,
              exposure_solar_three_seed=(read(HERE/"exposure_replay.json") if (HERE/"exposure_replay.json").is_file() else None),
              solar_memory_three_seed=solar["pack2"]["core"],
              open_world=dict(tartanair_sequences=all_tartan,tartanair_macro=view,vkitti2=vkitti),
              memory_off_shared_lora=shared, empirical_four_step_ceiling=ceiling,vbench=report_vbench())
    (HERE/"leaderboard.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    from plot_leaderboard import plot
    plot(data,HERE/"fig_cwm_membench_radar.png")
    from write_report import report
    report(data,manifest,HERE)


if __name__=="__main__":
    main()
