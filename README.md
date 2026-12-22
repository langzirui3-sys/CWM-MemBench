# CWM-MemBench

**Code World Model 长时记忆与跨视角回访基准套件（轻量分发版）**

本仓库整理了 `CWM-MemBench` 从 **v1 → v2 → v3** 的完整评测代码、锁定协议清单、场景构造脚本与静态对比图，重点包含面向**动态物体搬运（Dynamic Rigid / Transport / Compose）**与**离屏状态变更（Off-Screen State Edit）**的评测协议与防鬼影指标。

> 为保持仓库极轻量且零敏感信息，本仓库**仅包含代码、清单、文档与静态对比 PNG（总计约 11 MB）**，不包含大体积视频文件、模型权重或原始集群资产包。

---

## 目录结构

```text
CWM-MemBench/
├── v1/        # 主评测集（100 条协议清单，含 16 条动态赛道 + 独立评测器 eval_cwm_membench.py）
├── v2/        # 静态/零样本扩展集（132 条 test_ready 清单与盲测协议）
├── v3/        # 去特定渲染器化统一契约与多模型适配器（WorldMem/DFoT/Matrix-Game/WhiteBox CWM）
├── scenes/    # 确定性白模场景构造与校验参考脚本（canary_manifest.json, upstream_build_canary_v2.py 等）
└── examples/  # 动态与静态回访关键帧对比图（PNG）
```

---

## 快速聚焦：Dynamic Benchmark（Track 2）

动态评测入口位于 [`v1/`](v1/)：
- **清单与锁定帧对**：[`v1/cwm_membench_manifest.json`](v1/cwm_membench_manifest.json)
  - `rigid_01..08`（刚体移动，30s / 720 帧）
  - `transport_01..04`（跨位置搬运，36s / 864 帧）
  - `compose_01..04`（多源组合，40s / 960 帧）
  - `vkitti_vehicle_01`（开放世界动态车辆，600 帧）
- **核心指标**（实现于 [`v1/metric_kernels.py`](v1/metric_kernels.py) 与 [`v1/eval_cwm_membench.py`](v1/eval_cwm_membench.py)）：
  - **搬走物体重现保真（MOR）**：`MOR-LPIPS` ↓、`MOR-DINOv2` ↑、`MOR-Hist` ↑ —— 检查物体随局部 `SE(3)` 位姿移动到新位置后，纹理与身份是否保持一致；
  - **旧坑位防残影（SGR）**：`SGR-DINO` ↓、`SGR-Hist` ↓ —— 在物体离开的等位姿旧位置（`exact_pose_old_site_pairs` + `old_location` 掩码）检查背景是否正确恢复、无残留鬼影。

---

## 如何用动态 Benchmark 评测 `WorldRender` 或其他视频世界模型

### 1. 准备输入资产
`v1/cwm_membench_manifest.json` 中记录了各场景的 `--asset-root` 相对目录树与校验哈希。由于原始多百帧 `depth.f32` 与 `matched_masks.npz` 资产体积较大，本轻量代码仓未内置原始二进制资产：
- 若已有共享资产包，直接将目录传给 `--asset-root`；
- 若需从零重造白模/深度/相机与锁定掩码，可参考 [`scenes/upstream_build_canary_v2.py`](scenes/upstream_build_canary_v2.py)（含 `rigid_03..08` 等，需 Open-CWM 渲染环境与 `PyAV`）。

### 2. 为 `WorldRender` 构造推理输入
1. 读取每个动态场景的 `first_frame.png`、`cameras.json`、`depth.f32` 与 `prompts/000.txt`；
2. 用深度与相机几何渲染中性着色白模视频（`WorldRender` 不依赖特定渲染器私密潜空间编码，也不读取物体级 `instance_id` / `SE(3)` 搬运日志，从而可直接检验纯相机视角记忆在动态场景上的表现边界）；
3. 将生成的 `.mp4` / 帧目录 / `.npy` 对齐到清单分辨率（`640×352` 或 `832×480`）后运行：

```bash
python v1/eval_cwm_membench.py \
  --case rigid_02 \
  --video /path/to/worldrender_rigid_02.mp4 \
  --asset-root /path/to/asset_root \
  --output /tmp/rigid_02_score.json
```

> **评测口径说明**：`rigid_* / transport_* / compose_*` 属于白模可控因果诊断子集，无外部实拍 GT，`MOR / SGR` 依据同场景锁定的共享首访参考或自身首访计算（详见 [`v1/DATA_CONTRACT.md`](v1/DATA_CONTRACT.md)）。若需在带外部真实拍摄 RGB 的写实轨迹上评测，请使用 [`v3/DATA_CONTRACT_V3.md`](v3/DATA_CONTRACT_V3.md) 与 [`v3/eval_membench_v3.py`](v3/eval_membench_v3.py)。

---

## 本地单元测试

```bash
# v1 评测器单元测试（不依赖 GPU 与外部资产包）
python -m unittest discover -s v1 -p 'test_*.py' -v

# v3 契约与适配器单元测试
python -m unittest discover -s v3 -p 'test_*.py' -v
```

---

## 静态效果对比示例（`examples/`）

| 示例图 | 说明 |
|---|---|
| [`examples/dyn1_rigid01_crimson_kiosk_contact.png`](examples/dyn1_rigid01_crimson_kiosk_contact.png) | `rigid_01` 刚体移动回访关键帧对照 |
| [`examples/dyn2_rigid02_terracotta_crate_contact.png`](examples/dyn2_rigid02_terracotta_crate_contact.png) | `rigid_02` 刚体移动与旧坑位对照 |
| [`examples/dyn3_transport04_glazed_spheres_contact.png`](examples/dyn3_transport04_glazed_spheres_contact.png) | `transport_04` 跨区域搬运对照 |
| [`examples/dyn_anchors_audit.png`](examples/dyn_anchors_audit.png) | 动态首访锚点与掩码核验 |
