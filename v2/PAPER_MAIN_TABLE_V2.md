# CWM-MemBench v2 主表

## Panel A · Streaming CWM 归档

保留 288 格。原协议使用各臂自己的首访帧。缺少原始资产的格保留历史标签，共享 Bare 统一复评尚未覆盖这 288 格。

括号内为该指标有观测值的格数。逐格场景、种子、指标及原始评分 SHA-256 见 `metrics.json`。

| Method | Cells | ROI-LPIPS | DINOv2 | MOR-LPIPS | MOR-Hist | SAR AP | UCR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bare | 48 | 0.42364 (24) | 0.42728 (24) | 0.39781 (12) | 0.53588 (12) | 0.34715 (12) | 0.81933 (12) |
| Closing-the-Loop | 48 | 0.35992 (24) | 0.54300 (24) | 0.37054 (12) | 0.66016 (12) | 0.35790 (12) | 0.85193 (12) |
| Compressed KV | 48 | 0.43193 (24) | 0.41327 (24) | 0.40185 (12) | 0.54337 (12) | 0.33156 (12) | 0.82356 (12) |
| Explicit 3D Warp | 48 | 0.35519 (24) | 0.52806 (24) | 0.36939 (12) | 0.63986 (12) | 0.36282 (12) | 0.83497 (12) |
| ProxyMem | 48 | 0.23384 (24) | 0.65982 (24) | 0.32721 (12) | 0.67715 (12) | 0.46559 (12) | 0.92042 (12) |
| S1-SolarWM | 48 | 0.25044 (24) | 0.65528 (24) | 0.35473 (12) | 0.64859 (12) | 0.36920 (12) | 0.89717 (12) |

## Panel B · SolarRenderer 开发集

6 协议来自 5 个源场景。已归档的共享 Bare 复评为 42 格。本轮新增对照已得分 12/12 格。`ctl` 为固定 γ=1.0 的 Closing-the-Loop，`warp` 为显式 3D Warp。

| Scene | Method | ROI-LPIPS | PSNR | DINOv2 | MOR-LPIPS | MOR-Hist | SGR DINO | SAR AP | UCR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| atrium | bare | 0.28045 | 11.06607 | 0.74866 | — | — | — | — | — |
| atrium | coarse | 0.07071 | 18.21045 | 0.90013 | — | — | — | — | — |
| atrium | ctl | 0.22711 | 11.93250 | 0.77489 | — | — | — | — | — |
| atrium | hybrid | 0.06991 | 18.31614 | 0.90093 | — | — | — | — | — |
| atrium | micro | 0.11064 | 16.84334 | 0.86073 | — | — | — | — | — |
| atrium | pose | 0.07092 | 18.23165 | 0.90327 | — | — | — | — | — |
| atrium | sg | 0.07203 | 18.14935 | 0.90041 | — | — | — | — | — |
| atrium | visual | 0.12670 | 15.18397 | 0.84395 | — | — | — | — | — |
| atrium | warp | 0.08494 | 18.22170 | 0.88754 | — | — | — | — | — |
| office_01 | bare | 0.08798 | 18.55919 | 0.88033 | — | — | — | — | — |
| office_01 | coarse | 0.03285 | 23.74374 | 0.91326 | — | — | — | — | — |
| office_01 | ctl | 0.04102 | 22.13290 | 0.91191 | — | — | — | — | — |
| office_01 | hybrid | 0.03257 | 23.76994 | 0.91295 | — | — | — | — | — |
| office_01 | micro | 0.05030 | 21.28633 | 0.90045 | — | — | — | — | — |
| office_01 | pose | 0.03276 | 23.79425 | 0.91342 | — | — | — | — | — |
| office_01 | sg | 0.03317 | 23.63044 | 0.91517 | — | — | — | — | — |
| office_01 | visual | 0.03669 | 23.21339 | 0.91112 | — | — | — | — | — |
| office_01 | warp | 0.04080 | 22.54587 | 0.91247 | — | — | — | — | — |
| office_02_degraded_geo | bare | 0.28045 | 11.06607 | 0.74866 | — | — | — | — | — |
| office_02_degraded_geo | coarse | 0.06695 | 18.54124 | 0.89959 | — | — | — | — | — |
| office_02_degraded_geo | ctl | 0.19868 | 12.42043 | 0.78347 | — | — | — | — | — |
| office_02_degraded_geo | hybrid | 0.06751 | 18.50136 | 0.90052 | — | — | — | — | — |
| office_02_degraded_geo | micro | 0.07569 | 18.27983 | 0.90133 | — | — | — | — | — |
| office_02_degraded_geo | pose | 0.07216 | 18.00433 | 0.89971 | — | — | — | — | — |
| office_02_degraded_geo | sg | 0.07185 | 18.17597 | 0.90194 | — | — | — | — | — |
| office_02_degraded_geo | visual | 0.12670 | 15.18397 | 0.84395 | — | — | — | — | — |
| office_02_degraded_geo | warp | 0.22299 | 11.28393 | 0.77159 | — | — | — | — | — |
| rigid_01 | bare | 0.34278 | 13.71601 | 0.61566 | 0.35838 | 0.72390 | -0.29838 | — | — |
| rigid_01 | coarse | 0.12011 | 19.34753 | 0.78196 | 0.13714 | 0.91588 | -0.24743 | — | — |
| rigid_01 | ctl | 0.10169 | 20.28328 | 0.81826 | 0.28103 | 0.82217 | -0.24729 | — | — |
| rigid_01 | hybrid | 0.13617 | 18.87075 | 0.75235 | 0.20773 | 0.79226 | -0.23641 | — | — |
| rigid_01 | micro | 0.20844 | 17.56097 | 0.69516 | 0.31948 | 0.44710 | -0.25512 | — | — |
| rigid_01 | pose | 0.12063 | 19.43772 | 0.78903 | 0.13863 | 0.90630 | -0.25143 | — | — |
| rigid_01 | sg | 0.12111 | 19.50240 | 0.79535 | 0.13471 | 0.85562 | -0.23688 | — | — |
| rigid_01 | visual | 0.13496 | 19.28560 | 0.75524 | 0.21012 | 0.83825 | -0.21711 | — | — |
| rigid_01 | warp | 0.06587 | 24.89271 | 0.87674 | 0.22816 | 0.84584 | 0.02369 | — | — |
| state_01 | bare | 0.18819 | 16.10472 | 0.71724 | — | — | — | 0.29509 | 0.86304 |
| state_01 | coarse | 0.09227 | 18.48915 | 0.80700 | — | — | — | 0.52464 | 0.95547 |
| state_01 | ctl | 0.09776 | 19.68541 | 0.79123 | — | — | — | 0.43973 | 0.94474 |
| state_01 | hybrid | 0.10063 | 17.86083 | 0.78768 | — | — | — | 0.51212 | 0.95258 |
| state_01 | micro | 0.10126 | 18.27801 | 0.79385 | — | — | — | 0.52911 | 0.94794 |
| state_01 | pose | 0.09065 | 19.41204 | 0.81320 | — | — | — | 0.56419 | 0.95458 |
| state_01 | sg | 0.09663 | 19.59565 | 0.81515 | — | — | — | 0.56133 | 0.95666 |
| state_01 | visual | 0.11645 | 19.04300 | 0.76747 | — | — | — | 0.52405 | 0.94601 |
| state_01 | warp | 0.12193 | 21.34998 | 0.78016 | — | — | — | 0.11577 | 0.96520 |
| static_04_degraded_geo | bare | 0.32813 | 13.98731 | 0.49383 | — | — | — | — | — |
| static_04_degraded_geo | coarse | 0.09355 | 22.89056 | 0.81852 | — | — | — | — | — |
| static_04_degraded_geo | ctl | 0.22117 | 15.67730 | 0.64675 | — | — | — | — | — |
| static_04_degraded_geo | hybrid | 0.12087 | 20.37055 | 0.85418 | — | — | — | — | — |
| static_04_degraded_geo | micro | 0.17703 | 17.86606 | 0.77138 | — | — | — | — | — |
| static_04_degraded_geo | pose | 0.01621 | 28.57629 | 0.94127 | — | — | — | — | — |
| static_04_degraded_geo | sg | 0.02655 | 27.22327 | 0.91417 | — | — | — | — | — |
| static_04_degraded_geo | visual | 0.04248 | 24.47316 | 0.90416 | — | — | — | — | — |
| static_04_degraded_geo | warp | 0.31934 | 12.79553 | 0.53759 | — | — | — | — | — |

## TartanAir 未见场景盲测

4 个源场景通过 QSA 训练和验证血缘检查。已评分 32/32 格。

`pose` 为 Pose-FOV，`coarse` 为 ProxyMem Coarse-3D，`sg` 为 ProxyMem + SG-Router v2。

| Scene | Geometry | Method | ROI-LPIPS | PSNR | DINOv2 |
| --- | --- | --- | ---: | ---: | ---: |
| ArchVizTinyHouseDay | clean | bare | 0.35078 | 10.81760 | 0.55568 |
| ArchVizTinyHouseDay | clean | pose | 0.11842 | 19.71193 | 0.79262 |
| ArchVizTinyHouseDay | clean | coarse | 0.11798 | 19.91477 | 0.79274 |
| ArchVizTinyHouseDay | clean | sg | 0.12050 | 19.62426 | 0.79450 |
| ArchVizTinyHouseDay | degraded | bare | 0.35078 | 10.81760 | 0.55568 |
| ArchVizTinyHouseDay | degraded | pose | 0.13872 | 17.42983 | 0.77871 |
| ArchVizTinyHouseDay | degraded | coarse | 0.14384 | 17.51951 | 0.77773 |
| ArchVizTinyHouseDay | degraded | sg | 0.12334 | 19.27009 | 0.78875 |
| ModularNeighborhoodIntExt | clean | bare | 0.34111 | 9.88903 | 0.60104 |
| ModularNeighborhoodIntExt | clean | pose | 0.13900 | 15.60389 | 0.80724 |
| ModularNeighborhoodIntExt | clean | coarse | 0.13482 | 15.57400 | 0.80458 |
| ModularNeighborhoodIntExt | clean | sg | 0.14286 | 15.57177 | 0.79965 |
| ModularNeighborhoodIntExt | degraded | bare | 0.34111 | 9.88903 | 0.60104 |
| ModularNeighborhoodIntExt | degraded | pose | 0.13970 | 15.62182 | 0.80953 |
| ModularNeighborhoodIntExt | degraded | coarse | 0.13838 | 15.54316 | 0.81692 |
| ModularNeighborhoodIntExt | degraded | sg | 0.15315 | 15.36774 | 0.80218 |
| Rome | clean | bare | 0.27929 | 17.07945 | 0.64267 |
| Rome | clean | pose | 0.15982 | 21.34197 | 0.75810 |
| Rome | clean | coarse | 0.07459 | 24.83605 | 0.83364 |
| Rome | clean | sg | 0.07471 | 24.95666 | 0.83638 |
| Rome | degraded | bare | 0.27929 | 17.07945 | 0.64267 |
| Rome | degraded | pose | 0.15822 | 21.42823 | 0.75949 |
| Rome | degraded | coarse | 0.10640 | 23.18372 | 0.79179 |
| Rome | degraded | sg | 0.17218 | 20.97064 | 0.71913 |
| SeasideTown | clean | bare | 0.16528 | 15.66441 | 0.72222 |
| SeasideTown | clean | pose | 0.11327 | 18.30413 | 0.77891 |
| SeasideTown | clean | coarse | 0.08899 | 18.32602 | 0.81313 |
| SeasideTown | clean | sg | 0.10178 | 18.51468 | 0.79918 |
| SeasideTown | degraded | bare | 0.16528 | 15.66441 | 0.72222 |
| SeasideTown | degraded | pose | 0.11054 | 18.39791 | 0.78264 |
| SeasideTown | degraded | coarse | 0.08974 | 18.20210 | 0.81057 |
| SeasideTown | degraded | sg | 0.12487 | 17.82541 | 0.76989 |
