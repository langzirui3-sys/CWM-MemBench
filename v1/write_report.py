"""Write the benchmark report from the measured leaderboard."""
import json
from statistics import mean


def tab(headers,rows):
    return "\n".join(["| "+" | ".join(headers)+" |","|"+"|".join(["---"]*len(headers))+"|",
                      *["| "+" | ".join(str(x) for x in row)+" |" for row in rows]])


def benchmark_coverage(name,d):
    core="16 场景 × 3 种子" if name in d["main_streaming"]["Static"] else "—"
    retrieval=sum(name in item["arms"] for item in d["stress"]["readout_comparison"])
    plaza="3 种子" if name in ("Bare","ProxyMem") else "—"
    open_world=[]
    if name in d["open_world"]["vkitti2"]:
        open_world.append("VKITTI2 三种子")
    if name in d["open_world"]["tartanair_macro"]:
        open_world.append("18 TartanAir 序列")
    audit={"Shared-LoRA":"2 个八 chunk Off/Base",
           "M16 short-window Oracle":"6 场景四步短窗"}.get(name,"—")
    return (name,core,f"{retrieval} 场景" if retrieval else "—",plaza," + ".join(open_world) or "—",audit)


def exposure_summary(d):
    raw=d.get("exposure_solar_three_seed")
    if not raw:
        return ""
    before,after=([r["metrics"]["exposure_all"]["mean"] for r in raw["rows"] if r["role"]==name]
                  for name in ("Bare","Default"))
    return (f"static_04 三种子 60 秒内，亮度 ≥250 的像素比例均值由 Bare 的 {100*mean(before):.2f}% "
            f"降至 ProxyMem 的 {100*mean(after):.2f}%。ProxyMem seed 2 仍为 {100*after[2]:.2f}%。"
            "逐种子、分位数和关键帧见 [曝光复算回执](exposure_replay.json)。")


def report(d,m,out):
    core=d["main_streaming"]
    metrics=[("Static","roi_lpips"),("Dynamic","mor_lpips"),("State","sar_localization_ap")]
    chart="fig_cwm_membench_radar.png"
    tables=[
       "# CWM-MemBench v1 · Code World Model 长时记忆评测", "",
       "六赛道清单、锁定帧对的独立评测器、十个对照方法、ProxyMem 与 M16 四步短窗参照。"
       "榜单保留原协议、分辨率及匹配的场景和种子。", "",
       "## Benchmark 介绍与资产覆盖", "",
       tab(("赛道","协议与规模","主要指标","可运行记录 / 仅历史"),
       [(t["name"],desc,keys,f"{t['ready']} / {t['historical_only']}")
        for t,desc,keys in zip(m["tracks"],
            ("12 静态、20 留出闭环与 static_12 额外 180s 六轮回访", "8 刚体、4 搬运、4 组合",
             "4 原生状态编辑与 PROWBench 候选", "重复室内、退化几何、B1 噪声和 B2 粗化",
             "Plaza 22 个静止门区边界与 static_04 60s 压力", "16 TartanAir 环境、18 条协议序列与 VKITTI2"),
            ("ROI-LPIPS、PSNR、DINOv2","MOR-LPIPS、DINO、Hist、SGR",
             "SAR AP、UCR、Context SSIM","重访指标、Route ms、FPS、VRAM",
             "Canny px、RGB L1、亮度 ≥250 占比","等位姿非锚点 ROI"),
            strict=True)]), "",
       f"清单共 {len(m['cases'])} 条协议记录，{m['case_status_counts']['ready']} 条有校验的评分资产，"
       f"{m['case_status_counts']['historical_only']} 条保留锁定样本和历史回执。"
       "同一场景的 Streaming CWM、SolarRenderer、退化几何或长时扩展使用独立记录。"
       "待恢复的评分资产涉及 static_05–12、20 条留出闭环、static_12 的 180 秒扩展、"
       "rigid_03–08、state_02–04、Tartan 办公场景的五组 B1/B2 扰动与 VKITTI2。", "",
       "12 个场景的掩码由原场景脚本恢复，逐场景复核了首帧 SHA-256。"
       "两条有独立原件的校准场景逐数组复核，掩码完全一致。搬运与组合赛道同时复核了目标面积和等位姿旧坑位。"
       "恢复回执给出了每个掩码的校验值与共享盘位置。 [掩码恢复回执](mask_recovery_receipt.json)", "",
       "AncientTowns P000 在两组评测中使用各自的路线与帧对。vkitti_vehicle_01 有三种子存档与帧对，"
       "当前可访问归档缺原始条件和评测区域。PROWBench 有 10 条旧调度记录。"
       "公开样本优先考虑 indoor-cabinet 和 city-door。两条发布相机轨迹都没有精确等位姿的编辑前后帧对，"
       "直接符合离屏编辑协议的素材为 0。150 帧的相机与状态检查结果见清单。", "",
       "## 复跑验证与数据契约", "",
    ]
    parity=out/"evaluator_parity.json"
    if parity.is_file():
        rt=json.loads(parity.read_text())["metrics"]
        n=sum(row.get("count",0) for row in rt.values())
        maxima=[max(row.get("errors",{}).values(),default=0) for row in rt.values() if "errors" in row]
        tables.extend([f"在九章 CPU 用存档无损帧复评 {len(maxima)}/{len(rt)} 条参考配置，共 {n} 项数值，"
                       f"最大差 {max(maxima,default=0):g}。详情见 [复跑回执](evaluator_parity.json)。", ""])
    tables.extend([
       "[数据契约与命令](DATA_CONTRACT.md) · [锁定清单](cwm_membench_manifest.json) · [ICML LaTeX](cwm_membench_icml.tex)", "",
       "## 匹配协议榜单", "",
       "### 十个对照及两项参照的覆盖", "",
       tab(("方法","Streaming CWM 主表","检索抗压","静止门区","开放世界","独立审计"),
           [benchmark_coverage(name,d) for name in d["method_catalog"]]), "",
       "### Streaming CWM 主表", "",
       "M15 完整保留 288 个模型 × 场景 × 种子单元。下表在每个种子内对四个场景取平均，再报告三种子均值与样本标准差。"
       "Bare 为无外部检索的 Streaming CWM M2，ProxyMem 为锁定 v4 @2700。", "",
       tab(("方法","静态 ROI-LPIPS ↓","动态 MOR-LPIPS ↓","状态 SAR AP ↑"),
           [(name,*[f"{core[group][name]['metrics'][key]['mean']:.4f} ± {core[group][name]['metrics'][key]['std']:.4f}"
                    for group,key in metrics]) for name in core["Static"]]), "",
       "12 静态、16 动态与 20 留出闭环的覆盖表保存在 JSON。VKITTI2 单场景三种子与 TartanAir 独立呈现。", "",
       "### 开放世界泛化", "",
       "TartanAir 对 18 条协议序列等权聚合。每条序列的两种方法共用锁定首访和 ROI。", "",
       tab(("方法","TartanAir ROI-LPIPS ↓","PSNR dB ↑","DINOv2 ↑"),
           [(name,*[f"{row[k]:.4f}" for k in ("roi_lpips","psnr_db","dinov2")])
            for name,row in d["open_world"]["tartanair_macro"].items()]), "",
       tab(("方法","VKITTI2 ROI-LPIPS ↓","PSNR dB ↑","DINOv2 ↑"),
           [(name,*[f"{row[k]['mean']:.4f} ± {row[k]['std']:.4f}"
                    for k in ("roi_lpips","masked_psnr_db","dino_v2_patch_cosine")])
            for name,row in d["open_world"]["vkitti2"].items()]), "",
       "### 检索抗压与 Shared-LoRA", "",
       "下表使用 office_01、atrium 和 static_04_degraded_geo。ROI 按存档逐帧对排除 f0 后重新聚合，"
       "其他列沿用实际运行指标。MicroBlock 在完整检索套件仅覆盖三个场景。", "",
       tab(("策略","ROI-LPIPS ↓","DINOv2 ↑","PSNR dB ↑","Route ms ↓","采样 FPS ↑","分配显存 GiB ↓"),
           [(name,*[f"{v[k]:.4f}" for k in ("roi_lpips","roi_dinov2","psnr_db","route_ms","sampling_fps","peak_allocated_gib")])
            for name,v in d["stress"]["matched_macro"].items()]), "",
       "Shared-LoRA 的八 chunk 原生前缀审计中，两场景的 Max |Off−Base| 分别为 "
       f"{d['memory_off_shared_lora']['static_04']['shared']['max_abs']:.8f} 和 "
       f"{d['memory_off_shared_lora']['tartan_office_03']['shared']['max_abs']:.8f}，对应 Memory-Only 均为 0。"
       "Shared-LoRA 的长视频赛道分数留空。", "",
       "### 静止门区与四步短窗参考", "",
       tab(("指标","Bare","ProxyMem","调优 handoff"),
           [(name,*[f"{row[arm]['mean']:.4f} ± {row[arm]['sample_std']:.4f}" for arm in ("Bare","Default","P-W90-R30")])
            for name,row in d["stationary_solar_three_seed"].items()]), "",
       exposure_summary(d), "",
       "M16 四步短窗是相邻等位姿下的经验校准。跨 chunk 和跨种子参照见原始回执。", "",
       tab(("M16 场景","Bare 长时 LPIPS ↓","ProxyMem 长时 LPIPS ↓","四步短窗 LPIPS ↓"),
           [(name,f"{row['m2']['lpips']:.4f}",f"{row['proxymem']['lpips']:.4f}",f"{row['short_window']['lpips']:.4f}")
            for name,row in d["empirical_four_step_ceiling"].items()]), "",
       f"[六赛道分组柱状总览]({chart}) · [完整数据与来源哈希](leaderboard.json)", "",
       "## 归档视频的 VBench 通用质量", "",
       "使用官方 VBench 0.1.5 custom_input 五个维度。先在同场景内平均种子，再按场景平均。"
       "逐视频 MUSIQ 原始分按官方尺度除以 100。Diff 为 ProxyMem − Bare。95% 区间按场景成对抽样。", "",
    ])
    v=d["vbench"]
    if v.get("cohorts"):
        for name,c in v["cohorts"].items():
            rows=[(k,x["seed_scene_pairs"],f"{x['bare']:.5f}",f"{x['proxymem']:.5f}",
                   f"{x['delta']:+.5f}",f"[{x['bootstrap_95_ci'][0]:+.5f}, {x['bootstrap_95_ci'][1]:+.5f}]")
                  for k,x in c["dimensions"].items()]
            if rows:
                tables.extend([f"### {name}", "",tab(("维度","配对数","Bare","ProxyMem","Diff","95% CI"),rows), ""])
                positive=sum(r["delta"]>0 for r in c["dimensions"].values())
                negative=sum(r["delta"]<0 for r in c["dimensions"].values())
                unchanged=len(rows)-positive-negative
                tables.extend([f"五维配对均值中，{positive} 项上升、{negative} 项下降、{unchanged} 项持平。", ""])
        tables.extend(["Streaming CWM 主表六范式的记忆分数有回执。当前可访问共享盘缺对应 VBench 原始视频。"
                       "VBench 结论依据 SolarRenderer 和 TartanAir 的配对实测。未预设等效界值。", "",
                       "本次仅用单张 H100，对已生成帧做无损封装，生成次数 0。"
                       "有界 68 帧热身后测量另一段 68 帧。耗时包含各维度原生的模型加载、解码和评分。"
                       "完整计时、缺失项和 W&B 状态见 [VBench 回执](vbench_results.json)。", ""])
        profiles=[]
        for dim,p in v["full_profile"].items():
            small=v["bounded_smoke"][dim]
            if p and small:
                profiles.append((dim,f"{small['seconds']:.2f}",f"{p['seconds']:.2f}",
                                  f"{p['clips']/p['seconds']:.4f}",
                                  f"{p['allocated_gib']:.2f}",f"{p['reserved_gib']:.2f}"))
        if profiles:
            tables.extend([tab(("维度","有界耗时 s","完整耗时 s","完整 clips/s","峰值分配 GiB","峰值保留 GiB"),
                               profiles), ""])
    else:
        tables.extend(["VBench 评分尚未写入当前榜单。", ""])
    tables.extend(["## 来源", "",
                   "- [VBench 官方源码](https://github.com/Vchitect/VBench/tree/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490)",
                   "- [PROWBench](https://huggingface.co/datasets/AlayaLab/PROWBench) · [TartanAir](https://tartanair.org/) · [VKITTI2](https://europe.naverlabs.com/research/computer-vision/proxy-virtual-worlds-vkitti-2/)", ""])
    (out/"CWM_MEMBENCH_REPORT.md").write_text("\n".join(tables),encoding="utf-8")
