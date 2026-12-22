# MemBench v3 数据契约（Renderer-Agnostic World Memory Contract）

> **隔离约束**：本契约与全部 v3 脚本及产物严格隔离在 `experiments/membench_v3/` 与 `results/membench_v3/`。严禁覆盖或写入 `results/cwm_membench_v1/`、`results/cwm_membench_v2/`、`results/icml_paper_main_table/`、`results/icml_final_blitz/`、`solar_qsa_cache/` 或 `icml_deep_sidechannel_qsa*`。

---

## 1. 核心原则：去 SolarRenderer 化与统一真值 RGB 硬规定

1. **禁止 SolarRenderer 内部耦合字段**：标准 Episode（`schema_version = "membench.v3.episode.1"`）严禁包含 `encoded.safetensors`、`encoded_condition`、`bare_rollout_sha256`、`solar_proxy_size` 等渲染器私密键，取消 `832×480`、`24 FPS`、`17-frame chunk` 与 Plaza `DOOR` 硬编码。
2. **统一真值 RGB 硬规定（Hard Ground-Truth Rule）**：
   - **所有写实轨道（`domain == "photoreal"`）** 强制 `reference_mode == "gt_rgb"`，必须使用原始数据集真值视频（`media/gt_rgb.*`）与锁死掩码作为唯一主榜评测参照：
     - 纯 RGB/Action 世界模型（WorldMem、DFoT、Matrix-Game、CamI2V 等）仅输入 `prefix_rgb + pose/action (+ prompt/event)`，与 `gt_rgb` + 遮罩对齐算分；
     - SolarRenderer 系列（Bare / Warp / CTL / ProxyMem）输入 `whitebox/geometry + prefix_rgb`，与**完全同一套 `gt_rgb` + 遮罩**对齐算分；
     - 评测器在代码层硬拦截写实轨道上的 `reference_override` 或 `shared_first_visit`。
   - **Shared Bare（`reference_mode == "shared_first_visit"`）** 仅允许用于无外部写实 RGB 真值的**白模可控因果诊断子集（`domain == "whitebox_diagnostic"`，如 `build_canary_v2` / Open-CWM）**。
3. **防退化双轨指标**：对每个回访对 `(t_first, t_return)`，同时报告 **GT 对齐返回分**（`gt_roi_lpips/psnr/dinov2`）、**首访忠实度护栏**（`first_visit_psnr_db`）与 **自洽回访分**（`self_roi_lpips/psnr/dinov2`），杜绝静态糊图刷分。
4. **分辨率自适应提交**：支持 `.npy`（`uint8 [T, H, W, 3]`）、无间隙帧目录（`000000.png`）或 `.mp4`（PyAV 解码）。任意模型可提交原生分辨率（宽高比相对 canonical 误差 $\le 5\%$），评测器自动按最近邻/区域插值对齐至规范掩码分辨率并在回执记录原生分辨率。

---

## 2. 标准 Canonical Episode 结构

```text
<episode_id>/
├── episode.json                # schema_version="membench.v3.episode.1", world_id, primary_track, domain, reference_mode
├── media/
│   └── gt_rgb.{mkv,npy}        # 写实轨道必需：原始真值 RGB
├── control/
│   ├── cameras.npz             # K [T,3,3], c2w [T,4,4] (OpenCV 右手米制坐标系)
│   ├── actions_continuous.npy  # [T-1, 6] 局部相对 6-DoF 增量 (dx, dy, dz, dyaw, dpitch, droll)
│   ├── actions_discrete.jsonl  # 离散 WASD + 鼠标转向 Token（适配 Matrix-Game 等交互模型）
│   ├── prompts.json            # 场景描述
│   └── events.jsonl            # [Track 3 必需] 离屏编辑指令日志
├── geometry/                   # [评测必需；Tier-1 纯 RGB 模型推理时严禁读取]
│   ├── depth_m.f16.npz         # 全分辨率 metric depth（米）
│   ├── instance_id.npz         # 逐像素实体 ID
│   ├── semantic_id.npz         # 统一语义类别
│   └── world_state.jsonl       # 实体 SE(3) 与 state_ver
└── annotations/
    ├── eval_pairs.json         # 非锚点锁死帧对 [first, return]，含 pair_type 与 loop_type
    └── masks.npz               # first, return, old_location, changed, context（Track 5 另配每场景 stationary_roi）
```

---

## 3. 六赛道配额与四级去重防泄露规范

| Track | 名称 | 独立源场景目标 | 测试序列目标 | 主指标 |
|---:|---|---:|---:|---|
| 1 | Long-Horizon Static Revisit | 30 | 45 | `gt_roi_lpips ↓`（≥70% 自然闭环） |
| 2 | Dynamic Rigid & Anti-Ghosting | 25 | 40 | `mor_lpips ↓`, `sgr_excess_dinov2 ↓` |
| 3 | Off-Screen State Edit | 20 | 35 | `sar_ap ↑`, `ucr ↑`（分列 `text_edit` / `proxy_edit`） |
| 4 | Memory Stress & Aliasing | 20 | 40 | `degraded_roi_lpips ↓`, `route_p95_ms ↓` |
| 5 | Stationary Stability & Exposure | 15 | 30 | `structural_canny_px ↓`, `overexposure ↓` |
| 6 | Real-World Zero-Shot Memory | 30 | 40 | `gt_roi_lpips ↓`（15 ScanNet++ + 15 DL3DV-10K） |

**四级防泄露硬约束（由 `lineage_v3.py` 与 `schema_v3.py` 自动强制执行）**：
1. **QSA 24 场景永久隔离**：禁止 `art-kubric/0001..0012, 0014`（13 场景）、7 个 `tartanground` 世界（`AbandonedFactory`, `AmusementPark`, `AncientTowns`, `CyberPunkDowntown`, `Gascola`, `Hospital`, `Office`）及 `vkitti2/Scene02,06,18,20` 进入 `test_ready`。
2. **未见池显式纳管**：`vkitti2/Scene01`（6 种天气统一归并计 1 个 `world_id`）与 `inputs/fancy20_a11..a20`（10 个建筑/动态车辆场景）显式纳入未见候选池。
3. **开发集永久隔离**：`office_01`、`atrium/office_02`、`rigid_01`、`state_01/plaza`、`static_04` 永久限定在 `dev` split。
4. **跨赛道源场景互斥**：每个 `world_id` 在 `test_ready` 中至多归属 **1 条 `primary_track`**，严禁跨赛道重复计数。

---

## 4. 权重拉取与存储守则

- **Hugging Face 缓存隔离**：拉取受限/开源权重与数据集时请显式设置独立的 `HF_HOME`，避免误读宿主机共享 `/root/.cache/huggingface`，并严禁将 token 写入仓库、日志或报告。
- **按需抽取控制存储**：Track 6 的 ScanNet++（15 场景）+ DL3DV-10K（15 场景）建议采用按需抽段下载，控制在 **40–80 GB** 以内。
- **观测与 Profiling**：GPU 推理与评测建议记录端到端/分项耗时与峰值显存。
