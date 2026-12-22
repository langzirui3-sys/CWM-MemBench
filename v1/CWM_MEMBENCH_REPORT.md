# CWM-MemBench v1 · Code World Model 长时记忆评测

六赛道清单、锁定帧对的独立评测器、十个对照方法、ProxyMem 与 M16 四步短窗参照。榜单保留原协议、分辨率及匹配的场景和种子。

## Benchmark 介绍与资产覆盖

| 赛道 | 协议与规模 | 主要指标 | 可运行记录 / 仅历史 |
|---|---|---|---|
| Static Revisit | 12 静态、20 留出闭环与 static_12 额外 180s 六轮回访 | ROI-LPIPS、PSNR、DINOv2 | 5 / 29 |
| Dynamic Rigid & Ghosting | 8 刚体、4 搬运、4 组合 | MOR-LPIPS、DINO、Hist、SGR | 12 / 6 |
| Off-Screen State Edit | 4 原生状态编辑与 PROWBench 候选 | SAR AP、UCR、Context SSIM | 2 / 3 |
| Retrieval Stress | 重复室内、退化几何、B1 噪声和 B2 粗化 | 重访指标、Route ms、FPS、VRAM | 19 / 5 |
| Stationary Jitter & Exposure | Plaza 22 个静止门区边界与 static_04 60s 压力 | Canny px、RGB L1、亮度 ≥250 占比 | 2 / 0 |
| Open-World Zero-Shot | 16 TartanAir 环境、18 条协议序列与 VKITTI2 | 等位姿非锚点 ROI | 18 / 1 |

清单共 100 条协议记录，56 条有校验的评分资产，44 条保留锁定样本和历史回执。同一场景的 Streaming CWM、SolarRenderer、退化几何或长时扩展使用独立记录。待恢复的评分资产涉及 static_05–12、20 条留出闭环、static_12 的 180 秒扩展、rigid_03–08、state_02–04、Tartan 办公场景的五组 B1/B2 扰动与 VKITTI2。

12 个场景的掩码由原场景脚本恢复，逐场景复核了首帧 SHA-256。两条有独立原件的校准场景逐数组复核，掩码完全一致。搬运与组合赛道同时复核了目标面积和等位姿旧坑位。恢复回执给出了每个掩码的校验值与共享盘位置。 [掩码恢复回执](mask_recovery_receipt.json)

AncientTowns P000 在两组评测中使用各自的路线与帧对。vkitti_vehicle_01 有三种子存档与帧对，当前可访问归档缺原始条件和评测区域。PROWBench 有 10 条旧调度记录。公开样本优先考虑 indoor-cabinet 和 city-door。两条发布相机轨迹都没有精确等位姿的编辑前后帧对，直接符合离屏编辑协议的素材为 0。150 帧的相机与状态检查结果见清单。

## 复跑验证与数据契约

在九章 CPU 用存档无损帧复评 28/28 条参考配置，共 774 项数值，最大差 0。详情见 [复跑回执](evaluator_parity.json)。

[数据契约与命令](DATA_CONTRACT.md) · [锁定清单](cwm_membench_manifest.json) · [ICML LaTeX](cwm_membench_icml.tex)

## 匹配协议榜单

### 十个对照及两项参照的覆盖

| 方法 | Streaming CWM 主表 | 检索抗压 | 静止门区 | 开放世界 | 独立审计 |
|---|---|---|---|---|---|
| Bare | 16 场景 × 3 种子 | — | 3 种子 | VKITTI2 三种子 + 18 TartanAir 序列 | — |
| Closing-the-Loop | 16 场景 × 3 种子 | — | — | VKITTI2 三种子 | — |
| Explicit 3D Warp | 16 场景 × 3 种子 | — | — | VKITTI2 三种子 | — |
| Compressed KV | 16 场景 × 3 种子 | — | — | VKITTI2 三种子 | — |
| S1-SolarWM | 16 场景 × 3 种子 | — | — | VKITTI2 三种子 | — |
| ProxyMem | 16 场景 × 3 种子 | — | 3 种子 | VKITTI2 三种子 + 18 TartanAir 序列 | — |
| Shared-LoRA | — | — | — | — | 2 个八 chunk Off/Base |
| Pose-FOV | — | 6 场景 | — | — | — |
| Pure-Visual | — | 6 场景 | — | — | — |
| Hybrid-GeoVis | — | 6 场景 | — | — | — |
| MicroBlock-2×2 | — | 3 场景 | — | — | — |
| M16 short-window Oracle | — | — | — | — | 6 场景四步短窗 |

### Streaming CWM 主表

M15 完整保留 288 个模型 × 场景 × 种子单元。下表在每个种子内对四个场景取平均，再报告三种子均值与样本标准差。Bare 为无外部检索的 Streaming CWM M2，ProxyMem 为锁定 v4 @2700。

| 方法 | 静态 ROI-LPIPS ↓ | 动态 MOR-LPIPS ↓ | 状态 SAR AP ↑ |
|---|---|---|---|
| Bare | 0.4817 ± 0.0194 | 0.3978 ± 0.0228 | 0.3471 ± 0.0908 |
| Closing-the-Loop | 0.3924 ± 0.0454 | 0.3705 ± 0.0158 | 0.3579 ± 0.0849 |
| Explicit 3D Warp | 0.3977 ± 0.0220 | 0.3694 ± 0.0097 | 0.3628 ± 0.1076 |
| Compressed KV | 0.4819 ± 0.0213 | 0.4019 ± 0.0246 | 0.3316 ± 0.0825 |
| S1-SolarWM | 0.2321 ± 0.0145 | 0.3547 ± 0.0187 | 0.3692 ± 0.1087 |
| ProxyMem | 0.1857 ± 0.0058 | 0.3272 ± 0.0098 | 0.4656 ± 0.0808 |

12 静态、16 动态与 20 留出闭环的覆盖表保存在 JSON。VKITTI2 单场景三种子与 TartanAir 独立呈现。

### 开放世界泛化

TartanAir 对 18 条协议序列等权聚合。每条序列的两种方法共用锁定首访和 ROI。

| 方法 | TartanAir ROI-LPIPS ↓ | PSNR dB ↑ | DINOv2 ↑ |
|---|---|---|---|
| Bare | 0.2386 | 14.4945 | 0.6713 |
| ProxyMem | 0.1356 | 18.9367 | 0.7751 |

| 方法 | VKITTI2 ROI-LPIPS ↓ | PSNR dB ↑ | DINOv2 ↑ |
|---|---|---|---|
| Bare | 0.2940 ± 0.0050 | 11.8571 ± 1.3448 | 0.5414 ± 0.0432 |
| Closing-the-Loop | 0.2857 ± 0.0020 | 12.2644 ± 1.3833 | 0.4920 ± 0.1398 |
| Explicit 3D Warp | 0.2899 ± 0.0204 | 11.8911 ± 0.8184 | 0.5402 ± 0.0494 |
| Compressed KV | 0.2903 ± 0.0158 | 12.0058 ± 1.2251 | 0.4830 ± 0.0692 |
| S1-SolarWM | 0.2798 ± 0.0252 | 12.5075 ± 0.1846 | 0.5468 ± 0.0563 |
| ProxyMem | 0.2322 ± 0.0263 | 14.7193 ± 0.4744 | 0.6400 ± 0.0382 |

### 检索抗压与 Shared-LoRA

下表使用 office_01、atrium 和 static_04_degraded_geo。ROI 按存档逐帧对排除 f0 后重新聚合，其他列沿用实际运行指标。MicroBlock 在完整检索套件仅覆盖三个场景。

| 策略 | ROI-LPIPS ↓ | DINOv2 ↑ | PSNR dB ↑ | Route ms ↓ | 采样 FPS ↑ | 分配显存 GiB ↓ |
|---|---|---|---|---|---|---|
| Pose-FOV | 0.0400 | 0.9193 | 23.5341 | 47.1296 | 2.6861 | 68.2657 |
| Pure-Visual | 0.0686 | 0.8864 | 20.9568 | 1511.4298 | 2.1725 | 68.2656 |
| Hybrid-GeoVis | 0.0745 | 0.8894 | 20.8189 | 800.1472 | 2.3384 | 68.2656 |
| MicroBlock-2×2 | 0.1127 | 0.8442 | 18.6652 | 1381.4184 | 1.1166 | 69.7308 |
| Coarse-3D | 0.0657 | 0.8773 | 21.6149 | 3.9643 | 2.6558 | 68.2654 |

Shared-LoRA 的八 chunk 原生前缀审计中，两场景的 Max |Off−Base| 分别为 3.56625986 和 4.21945238，对应 Memory-Only 均为 0。Shared-LoRA 的长视频赛道分数留空。

### 静止门区与四步短窗参考

| 指标 | Bare | ProxyMem | 调优 handoff |
|---|---|---|---|
| Stationary RGB L1 ↓ | 0.0136 ± 0.0011 | 0.0196 ± 0.0011 | 0.0101 ± 0.0007 |
| Vertical Canny displacement (px) ↓ | 0.7391 ± 0.1039 | 1.1264 ± 0.0648 | 0.5317 ± 0.0474 |
| State SAR AP, f684 ↑ | 0.2896 ± 0.0049 | 0.6162 ± 0.0924 | 0.6180 ± 0.0766 |
| UCR, f684 ↑ | 0.8866 ± 0.0204 | 0.9521 ± 0.0111 | 0.9619 ± 0.0050 |
| Context SSIM, f684 ↑ | 0.5616 ± 0.0159 | 0.6914 ± 0.0411 | 0.7277 ± 0.0403 |
| Handoff skips | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 23.0000 ± 1.7321 |

static_04 三种子 60 秒内，亮度 ≥250 的像素比例均值由 Bare 的 29.70% 降至 ProxyMem 的 8.14%。ProxyMem seed 2 仍为 23.87%。逐种子、分位数和关键帧见 [曝光复算回执](exposure_replay.json)。

M16 四步短窗是相邻等位姿下的经验校准。跨 chunk 和跨种子参照见原始回执。

| M16 场景 | Bare 长时 LPIPS ↓ | ProxyMem 长时 LPIPS ↓ | 四步短窗 LPIPS ↓ |
|---|---|---|---|
| static_04 | 0.5438 | 0.1648 | 0.0284 |
| static_12 | 0.3478 | 0.1037 | 0.0376 |
| tartan_office_01 | 0.2837 | 0.1833 | 0.0622 |
| tartan_office_03 | 0.3317 | 0.0735 | 0.0330 |
| rigid_01 | 0.4347 | 0.2808 | 0.0411 |
| rigid_02 | 0.5210 | 0.4148 | 0.0316 |

[六赛道分组柱状总览](fig_cwm_membench_radar.png) · [完整数据与来源哈希](leaderboard.json)

## 归档视频的 VBench 通用质量

使用官方 VBench 0.1.5 custom_input 五个维度。先在同场景内平均种子，再按场景平均。逐视频 MUSIQ 原始分按官方尺度除以 100。Diff 为 ProxyMem − Bare。95% 区间按场景成对抽样。

### Solar

| 维度 | 配对数 | Bare | ProxyMem | Diff | 95% CI |
|---|---|---|---|---|---|
| subject_consistency | 15 | 0.80924 | 0.85026 | +0.04102 | [+0.01208, +0.06996] |
| background_consistency | 15 | 0.90629 | 0.92003 | +0.01374 | [+0.00399, +0.02349] |
| motion_smoothness | 15 | 0.97364 | 0.97413 | +0.00049 | [-0.00181, +0.00258] |
| aesthetic_quality | 15 | 0.50280 | 0.50331 | +0.00051 | [-0.01537, +0.02251] |
| imaging_quality | 15 | 0.62490 | 0.71132 | +0.08642 | [+0.00573, +0.19620] |

五维配对均值中，5 项上升、0 项下降、0 项持平。

### Tartan

| 维度 | 配对数 | Bare | ProxyMem | Diff | 95% CI |
|---|---|---|---|---|---|
| subject_consistency | 6 | 0.71328 | 0.71645 | +0.00317 | [-0.00132, +0.00813] |
| background_consistency | 6 | 0.87857 | 0.88065 | +0.00208 | [+0.00031, +0.00364] |
| motion_smoothness | 6 | 0.95762 | 0.95786 | +0.00025 | [-0.00026, +0.00070] |
| aesthetic_quality | 6 | 0.44832 | 0.45343 | +0.00511 | [+0.00336, +0.00747] |
| imaging_quality | 6 | 0.56147 | 0.58082 | +0.01935 | [+0.00155, +0.03846] |

五维配对均值中，5 项上升、0 项下降、0 项持平。

Streaming CWM 主表六范式的记忆分数有回执。当前可访问共享盘缺对应 VBench 原始视频。VBench 结论依据 SolarRenderer 和 TartanAir 的配对实测。未预设等效界值。

本次仅用单张 H100，对已生成帧做无损封装，生成次数 0。有界 68 帧热身后测量另一段 68 帧。耗时包含各维度原生的模型加载、解码和评分。完整计时、缺失项和 W&B 状态见 [VBench 回执](vbench_results.json)。

| 维度 | 有界耗时 s | 完整耗时 s | 完整 clips/s | 峰值分配 GiB | 峰值保留 GiB |
|---|---|---|---|---|---|
| subject_consistency | 2.43 | 534.76 | 0.0785 | 0.37 | 0.41 |
| background_consistency | 2.55 | 390.47 | 0.1076 | 57.44 | 70.83 |
| motion_smoothness | 1.26 | 367.39 | 0.1143 | 6.47 | 7.79 |
| aesthetic_quality | 5.30 | 382.93 | 0.1097 | 1.19 | 1.38 |
| imaging_quality | 2.40 | 674.67 | 0.0623 | 0.87 | 1.20 |

## 来源

- [VBench 官方源码](https://github.com/Vchitect/VBench/tree/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490)
- [PROWBench](https://huggingface.co/datasets/AlayaLab/PROWBench) · [TartanAir](https://tartanair.org/) · [VKITTI2](https://europe.naverlabs.com/research/computer-vision/proxy-virtual-worlds-vkitti-2/)
