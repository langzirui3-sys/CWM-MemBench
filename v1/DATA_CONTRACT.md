# CWM-MemBench 数据契约

## 场景和资产

每条清单记录使用唯一的 id。scene 可以跨协议重复。提交以 id 为准，尤其注意 Streaming CWM 640×352、SolarRenderer 832×480、TartanAir 日景稳像，以及同一场景的不同片长。

- resolution 定义 [宽, 高]，frames 是可见帧数，fps 是原始生成帧时间轴。TartanAir 稳像对比视频可以用不同播放帧率展示，其对齐评分仍使用清单中的原始帧序。
- eval_pairs 用零基 [first, return]。剔除 f0 和历史协议指定的 anchor pair。stationary_pairs 固定为 Plaza 选择的 22 对相邻边界。
- 搬运与组合的 MOR 帧对按目标物体配对。每个目标的等位姿旧坑位帧对写入 exact_pose_old_site_pairs，单独用于计算 SGR。
- sha256_subject 说明顶层摘要绑定的对象。可运行记录的 cameras、depth、matched_masks.npz、scorer weights 有各自独立摘要。未恢复的原始资产以 historical_only 标识。原始输入证据不能由重新配对或相似场景替代。
- 掩码以 NPZ 的布尔数组保存。first 和 return 对应对象或 ROI。old_location 为旧坑位，changed 和 context 分别为编辑区及稳定区域。mask_indices 给出帧对到掩码行的索引。移动物体的附近背景由原接受协议从当帧掩码排除区域计算。
- 重投影 ROI 使用摄像机 K/R/C、深度和固定中心裁剪。清单锁定深度文件和帧序。TartanAir 两组要求与归档相同的共享 Bare 首访参考。稳像旧协议在共享深度不足时只允许等原始位姿的中心 ROI。
- 共享首访参考的每个有效 RGB 帧均有 reference_rgb_sha256。摘要绑定按行排列的 uint8 RGB 像素。重新封装参考视频时需保持这些像素逐字节相同。
- 需重新取得资产时保留原始目录层级。--asset-root 对应原 /mnt/dataset 的相对目录树。正式开放打包应沿用上游授权和署名。安装本评测器无需下载或加载生成模型。

## 提交格式

--video 支持 MP4、RGB 帧目录及 uint8 NPY。MP4 要求视频轨分辨率、帧数、FPS 符合清单。帧目录以数字结尾的文件名指定 0 起且无间隙的帧序，例如 000000.png。NPY 形状为 [T,H,W,3]、颜色为 RGB，供无损复跑。

--runtime 接受已有 rollout.json 或下述简式计时文件。没有实测字段时对应值为空。显示帧率、稳态采样 FPS、端到端 FPS 独立。

    {
      "timing": {"frames": 720, "end_to_end_s": 280.1, "sampling_fps": 2.67, "route_ms": 32.5},
      "vram": [{"device": "cuda:0", "allocated": 60.0, "reserved": 65.0}]
    }

显存以 GiB 计。直接使用归档 rollout 时，Route ms 从明确的路由样本计算。只有累计 route_s 时，先做逐 chunk 差分，再排除头 6 个 warm-up chunk。--off-latents 和 --base-latents 必须同时给出相同形状、相同浮点 dtype 的完整 NPY。Max |Off−Base| 用逐元素比较得到。单份视频不能提供这一审计。

## 运行

Python 3.12。使用 NumPy、PyAV、OpenCV 4.10、Torch、TorchVision 和 Transformers。无损历史复跑版本见 evaluator_parity.json。权重使用清单中的 AlexNet、LPIPS v0.1、DINOv2-small SHA。--weights 可替换挂载路径，摘要仍须相同。默认复用清单锁定的参考轨，也可用 --reference 指定等价的已验证首访视频。

    python eval_cwm_membench.py --case solar.state_01 \
      --video /path/to/result.mp4 --runtime /path/to/rollout.json --output /tmp/state.json

    python eval_cwm_membench.py --case tartan.gimbal.ArchVizTinyHouseDay \
      --video /path/to/frames --output /tmp/world.json

    python eval_cwm_membench.py --submissions /path/to/submissions.json \
      --asset-root /mnt/dataset --output /tmp/membench.json

    python -m unittest -v test_eval_cwm_membench
    python verify_archive_parity.py

批量提交 JSON 包含由 case、video 和可选 runtime、reference、only、off_latents、base_latents 组成的对象数组。相对路径从该 JSON 所在目录解析。输出给出每条提交的指标和六赛道的已评分、失败、待提交场景。任一评分失败时仍写出诊断回执并返回非零退出码。

曝光是 RGB 8 位 Rec.709 加权亮度 ≥250 的像素占比。static_04 固定查询 f968、f985、f1104、f1427，另计算 1,440 帧的全段比例分布。边界默认每 17 帧，Plaza 使用锁定门区 ROI。Canny px 是竖向边缘的双向距离，某帧没有有效竖向边缘时该对的距离为空。

## 榜单与 VBench

build_leaderboard.py 从本目录同级的已验收机器指标重建 JSON、图和报告。缺覆盖的单元保持无值。M16 四步短窗以单独协议记录。

若需配合 VBench 计算辅助视频质量指标，请自行准备 Python 3.10+ 官方 `VBench` 环境与权重（本轻量代码仓未包含离线集群脚本与大体积视频资产）。
