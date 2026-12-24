# 基于单目视觉的减速带检测与距离测量系统

[减速带检测三阶段实验结果](docs/stage3/README.md) · [负样本构建、训练与复测](training/stage3/README.md)

项目计划使用 OpenCV 采集单目视频并对图像去畸变，再用 YOLO26n 检测减速带。以检测框底边中点近似减速带与地面的接触点，通过逆单应性变换计算它相对支架前端的前向距离和地面直线距离，单位为米。

已接入相机采集、去畸变、减速带检测、几何测距、跟踪、距离滤波和结果显示。默认使用模拟框。使用 YOLO26n 时请先按照[检测与评估](docs/detection.md)准备环境与权重，将 `configs/system.yaml` 中的 `pipeline.detection` 设为 `model`。

## 快速开始

```bash
pip install -r requirements.txt
```

模拟模式（不需要相机，用合成帧和 `configs/system.yaml` 里的假检测跑通整条链路）：

```bash
python main.py
```

使用匹配标定的相机和真实检测权重连续运行。原始帧先按 `camera.image_size_wh` 去畸变，再进行实时稳像和 YOLO 推理。按 Q 或 Esc 退出。

```bash
python main.py --mode camera --detection model --source 0 --max-frames 0
```

| 参数 | 说明 |
| --- | --- |
| `--config PATH` | 系统配置文件，默认 `configs/system.yaml` |
| `--mode camera\|simulate` | 覆盖 `run.mode` |
| `--detection model` | 使用真实模型，省略时采用配置文件中的检测来源 |
| `--stabilize` / `--no-stabilize` | 在模型推理前开启或关闭实时稳像，默认开启 |
| `--source SRC` | 覆盖 `camera.source`，`0` 为默认摄像头，也可填视频文件路径 |
| `--max-frames N` | 覆盖 `run.max_frames`，`0` 表示不限帧数 |
| `--no-display` | 不弹窗，用于无人值守运行和 CI |
| `--no-log` | 不写 `outputs/` 下的实验记录 CSV |

运行时配置都在 [configs/system.yaml](configs/system.yaml)：相机来源、采集分辨率、运行模式、检测来源（`simulated` / `model`）、接触点方法、最大测距范围，以及目标关联（`iou_threshold`、`max_age`）和滤波（`alpha`）参数。标定参数在 `configs/camera.yaml` 和 `configs/ground.yaml`，两者分辨率必须一致。

每次运行会在 `outputs/` 下生成一个 `pipeline_<时间戳>.csv`，逐检测记录时间戳、帧号、`track_id`、原始与滤波后的距离、有效标记和模块耗时；该目录已在 `.gitignore` 中忽略。

画面上的叠加层（`visualization/renderer.py`）会画出检测框、置信度、接触点、前向与地面直线距离和 FPS；无效距离显示为红框加 `distance: invalid`，不会被静默省略。

测试：

```bash
python -m pytest tests
```

## 实拍视频检测

安装适配设备的 PyTorch 和检测依赖，将单类权重放入 `weights/best.pt`。下例使用已标定相机的原始视频，默认先稳像再检测，开启历史帧关联并显示前向距离。已校正视频请改用 `--rectified` 并去掉 `--measure`。

```bash
python -m pip install -r requirements-detection.txt
python -m detection.video raw.mp4 --display --temporal --measure
```

## 目录说明

| 目录 | 用途 |
| --- | --- |
| `configs/` | 相机、地面标定和系统配置 |
| `camera/`、`calibration/` | 视频采集、相机标定和图像去畸变 |
| `scripts/`、`training/` | 数据预处理、标注检查、模型训练和验证 |
| `detection/`、`measurement/` | 减速带检测、接触点提取和几何测距 |
| `tracking/`、`visualization/` | 目标跟踪、距离滤波和结果显示 |
| `experiments/`、`tests/` | 静态与动态测距实验、精度评估和自动化测试 |
| `docs/` | 系统设计、模块接口和实验文档 |

原始素材、数据集、模型权重、训练记录和输出结果分别放在本地的 `data/`、`datasets/`、`weights/`、`runs/` 和 `outputs/`，这些目录已加入 Git 忽略列表。
