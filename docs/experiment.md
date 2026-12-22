# 整机实验：静态、动态与实时性

本文档记录整机实验的条件、真值采集方法、运行命令和结果。**结果表中的数值必须来自实地采集与实测真值，不得用模拟模式的输出顶替，也不得填入估算值**；未完成的格子保留 `待填`。

## 1. 实验目标

- 静态：支架固定在若干已知距离上，统计系统输出与该距离的偏差，以及同一场景下的波动。
- 动态：支架向减速带匀速接近，比较滤波前后与真值的跟随情况，统计波动、跳变和响应延迟。
- 实时性：统计帧率、单帧总耗时和各阶段耗时。

## 2. 实验条件

| 项 | 内容 |
| --- | --- |
| 相机型号与采集分辨率 | 待填（约定 1920×1080） |
| 标定参数版本 | `configs/camera.yaml` / `configs/ground.yaml`（记录提交号：待填） |
| 检测模型版本 | 待填（#8 交付后填写 `weights/best.pt` 版本与置信度阈值） |
| 稳像开关 | `pipeline.stabilize`（默认 `true`），本次实验取：待填；开关状态不同则耗时与坐标不可直接对比 |
| 支架与相机高度、俯仰 | 待填 |
| 距离定义 | 与真值一致：支架参考点到减速带**接触点**的前向距离，单位为米。开启稳像时测距使用 `calibrated_contact`，日志中同时记录 `contact`（画布坐标）与 `calibrated_contact`（去畸变坐标），与真值对照统一取后者 |
| 试场地与光照 | 待填 |
| 减速带规格 | 待填（高度、宽度） |

> 真值与系统输出的距离定义必须用同一个参考点。几何模块的手动验证口径见 `docs/measurement.md`（#4），两者不要混用不同的参考点。稳像开启后 `bbox` 相对检测器输入画布而非去畸变画布（见 `docs/interface.md`），因此取点必须用 `calibrated_contact`，不能拿 `contact` 直接送 `pixel_to_ground`。

## 3. 真值采集方法

### 3.1 静态

1. 用卷尺从支架参考点量到减速带接触点，取该读数作为该组视频的真值，记录时保留到厘米。
2. 每个距离重复录制多段（建议 ≥3 段），每段 ≥60 帧，支架不动、场景不动。
3. 真值直接写入 `truth.csv` 的 `true_distance_m` 列，逐帧同值；`frame` 从 1 开始与日志对齐。

建议距离档位：1.5、2、3、5、7、10 m（覆盖 `max_range_m` 的整个有效区间）。

### 3.2 动态

1. 在路面上按已知距离画出地面标记（如每 0.5 m 一道），记录每道标记到减速带接触点的距离。
2. 支架匀速接近并录制，记录录制帧率。
3. 逐帧回放，读出支架参考点越过每道标记的**帧号**，与标记距离组成 `frame,true_distance_m` 行。
4. 两道标记之间的帧**不写入真值表**，不做插值——避免把估算值当成真值。

## 4. 运行命令

```bash
# 静态：每个距离跑一次（实地实验必须加 --detection model）
python -m experiments.static_test --source data/static/3m.mp4 --distance 3.0 --detection model
python -m experiments.error_analysis --log outputs/static_3m/pipeline_*.csv --truth outputs/static_3m/truth.csv

# 动态：先整理真值表 data/dynamic/close_in_truth.csv
python -m experiments.dynamic_test --source data/dynamic/close_in.mp4 --truth data/dynamic/close_in_truth.csv --detection model
python -m experiments.error_analysis --log outputs/dynamic_close_in_truth/pipeline_*.csv --truth outputs/dynamic_close_in_truth/truth.csv
```

`configs/system.yaml` 默认 `pipeline.detection: simulated`，只用于验证链路和统计口径；实地实验必须通过 `--detection model`（或使用 `pipeline.detection: model` 的配置文件）加载 `weights/best.pt`。`--stabilize/--no-stabilize` 可覆盖 `pipeline.stabilize`，每轮实验需保持一致。

在仓库根目录执行（与 `docs/measurement.md` 里的 `-m experiments.*` 用法一致）；直接用 `python experiments/xxx.py` 会因为找不到 `main` 模块而失败。若命令行不展开通配符（如 PowerShell），请直接传入实际的 `pipeline_*.csv` 路径。

两条驱动脚本只负责"跑一遍 + 落地真值"，指标全部由 `error_analysis.py` 计算，结果写到日志同目录的 `metrics.csv` 与 `summary.md`。

`pipeline.max_range_m` 在 `configs/system.yaml` 中，默认 10 m；超出范围的检测会被判为无效，统计时计入有效率而不计入误差。

## 5. 指标定义

| 指标 | 定义 |
| --- | --- |
| MAE | 平均绝对误差，`mean(|预测 − 真值|)` |
| RMSE | 均方根误差，`sqrt(mean((预测 − 真值)²))` |
| MAPE | 平均绝对百分比误差，`mean(|预测 − 真值| / 真值) × 100%` |
| 偏差均值 | `mean(预测 − 真值)`，正值表示系统性偏远 |
| 相邻帧平均变化 | 同一 `track_id` 相邻有效帧距离差的绝对值均值，衡量抖动 |
| 跳变次数 | 相邻帧变化超过阈值（默认 0.3 m）的次数 |
| 响应延迟 | 滤波后首次进入"最终真值 ±10%"比原始值晚的帧数 |
| FPS | 由日志 `timestamp` 推算的实际处理帧率 |
| 分阶段耗时 | `stabilize_ms`、`detect_ms`、`measure_ms`、`render_ms`、`total_ms` 的均值与 p95 |
| 端到端延迟 | 帧被采集到结果输出的时间。当前日志无采集侧时间戳，暂以 `total_ms` 表示处理耗时，端到端延迟待补 |

## 6. 结果

> 待实地采集后填写。每张表都要注明对应的视频文件、真值表和 `error_analysis.py` 的输出路径。

### 6.1 静态精度

| 距离 (m) | MAE (m) | RMSE (m) | MAPE (%) | 偏差均值 (m) | 有效率 (%) |
| --- | --- | --- | --- | --- | --- |
| 1.5 | 待填 | 待填 | 待填 | 待填 | 待填 |
| 2 | 待填 | 待填 | 待填 | 待填 | 待填 |
| 3 | 待填 | 待填 | 待填 | 待填 | 待填 |
| 5 | 待填 | 待填 | 待填 | 待填 | 待填 |
| 7 | 待填 | 待填 | 待填 | 待填 | 待填 |
| 10 | 待填 | 待填 | 待填 | 待填 | 待填 |

### 6.2 动态跟随与滤波对比

| 指标 | 原始 | 滤波后 |
| --- | --- | --- |
| MAE (m) | 待填 | 待填 |
| RMSE (m) | 待填 | 待填 |
| 相邻帧平均变化 (m) | 待填 | 待填 |
| 跳变次数 | 待填 | 待填 |
| 响应延迟 (帧) | 参考 | 待填 |

同时记录：短时漏检的发生帧段（连续多少帧无检测）、距离跳变的幅度与出现位置、支架移动时相机振动对接触点的影响。

### 6.3 实时性

| 指标 | 数值 |
| --- | --- |
| FPS | 待填 |
| stabilize 均值 / p95 (ms) | 待填（未开启稳像时记 0） |
| detect 均值 / p95 (ms) | 待填 |
| measure 均值 / p95 (ms) | 待填 |
| render 均值 / p95 (ms) | 待填 |
| 单帧总耗时 均值 / p95 (ms) | 待填 |

## 7. 示例媒体

演示视频、原始日志与截图体积较大，不纳入版本库，统一放在组内共享目录：

- 共享目录路径：待填
- 目录结构：`videos/`（原始录制）、`logs/`（`outputs/` 整体打包）、`snapshots/`（代表性帧）

## 8. 复现注意事项

- 先确认 `configs/camera.yaml` 与 `configs/ground.yaml` 的版本与本次实验一致，否则距离基准会漂移。
- `pipeline.detection` 为 `simulated`（仓库默认）时，脚本只能验证链路与统计口径，**不可作为精度结论**；实地实验必须使用 `--detection model`（或配置中 `pipeline.detection: model`），并确认 `weights/best.pt` 已就绪、检测模型版本已记录。
- 每轮实验都要记录 `pipeline.stabilize` 的取值：开启时多出 `stabilize_ms`，且测距走 `calibrated_contact`；同一组对比必须在相同开关状态下采集。
- 真值表与日志的 `frame` 必须来自同一段视频的同一编号起点。
