# CWM-MemBench v2

本轮 `test_ready` 目标为至少 100 条，且至少 10 条包含有可复跑资产的离屏状态编辑。当前达标条数分别是 132 和 0。

| Split | Records |
|---|---:|
| dev | 6 |
| test_ready | 132 |
| legacy_historical | 44 |

测试条目覆盖 33 个独立源场景。正常和退化协议共享同源 Bare 参考，按场景统计独立样本。六赛道条目计数见配图。归一化综合榜需要同口径覆盖全部六赛道，目前保持待验收状态。

VBench 0.1.5 的历史记录包含 42 条视频与 210 项评分。本轮新增盲测已测 28/28 条独立视频，共 140/140 项评分。同场景的两种工况复用同一段 Bare 视频。

盲测已评分 32/32 格。Panel B 新增对照已评分 12/12 格，其中 12 格通过 Off/Base 零差和读档前缀逐位一致检查。

| Track | Dev cases | Test-ready cases | Historical cases |
| ---: | ---: | ---: | ---: |
| Static Revisit | 0 | 124 | 29 |
| Dynamic Rigid & Ghosting | 0 | 0 | 6 |
| Off-Screen State Edit | 0 | 0 | 3 |
| Retrieval Stress | 6 | 124 | 5 |
| Stationary Jitter & Exposure | 0 | 0 | 0 |
| Open-World Zero-Shot | 0 | 132 | 1 |


## VBench 0.1.5

以下各维度为四个独立源场景的宏平均，沿用 v1 的五个官方维度。Imaging 保留官方原始分值。

| Geometry | Method | Subject | Background | Motion smoothness | Aesthetic | Imaging |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| shared | bare | 0.70720 | 0.86483 | 0.93843 | 0.42410 | 62.56345 |
| clean | pose | 0.71227 | 0.86618 | 0.93975 | 0.42340 | 61.74105 |
| clean | coarse | 0.70802 | 0.86708 | 0.94008 | 0.42513 | 61.06701 |
| clean | sg | 0.70854 | 0.86580 | 0.94024 | 0.42534 | 60.99792 |
| degraded | pose | 0.71289 | 0.86664 | 0.93999 | 0.42576 | 61.82715 |
| degraded | coarse | 0.70896 | 0.86720 | 0.93999 | 0.42778 | 61.38845 |
| degraded | sg | 0.71146 | 0.86838 | 0.94183 | 0.42780 | 61.14384 |

