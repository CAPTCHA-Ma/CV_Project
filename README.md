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
| `scripts/`、`training/` | 数据预处理、标注检查、数据划分和配置示例 |
| `detection/`、`measurement/` | 减速带检测、接触点提取和几何测距 |
| `tracking/`、`visualization/` | 目标跟踪、距离滤波和结果显示 |
| `experiments/`、`tests/` | 静态与动态测距实验、精度评估和自动化测试 |
| `docs/` | 系统设计、模块接口和实验文档 |

原始素材、数据集、模型权重、训练记录和输出结果分别放在本地的 `data/`、`datasets/`、`weights/`、`runs/` 和 `outputs/`，这些目录已加入 Git 忽略列表。

## 标定与数据准备

推荐使用 Python 3.12，在仓库根目录运行以下脚本。当前安装下，相机光心垂足与支架前端中心在允许误差内视为重合，测距和真值采集使用同一原点。

目前支持从稳像视频中抽帧、YOLOv4 预标注、标注校验、按视频划分数据集，以及外部数据清洗与裁剪增强。

当前标定要求采集 **1920×1080 原始帧**。去畸变后保持相同尺寸，测距使用 `configs/camera.yaml` 中的 `rectification.P`。为复现实验，`calibration/fixtures/` 保留固定的标定原图和地面测点，复算命令见[标定文档](docs/calibration.md)。

两套独立数据的构建方法、分组与质检见[数据集说明](docs/dataset.md)。

## 提取待标注帧

在仓库根目录使用 Python 3.12、OpenCV 和 NumPy。扫描默认读取 `data/stabilized/` 下的视频，并使用 `weights/yolov4/detector.cfg` 和 `weights/yolov4/detector.weights`。如果已有不同文件名的 YOLOv4 模型，通过 `--cfg` 和 `--weights` 指定文件即可。

```powershell
python scripts/extract_frames.py scan
python scripts/extract_frames.py extract
```

1. `scan` 每秒检测 2 帧，保存各采样点的减速带分数到 `data/candidates/scan.csv`。可用 `scan 视频目录 --cfg 模型.cfg --weights 模型.weights --class-id 1` 指定其他输入。这里的类别 1 对应YOLOv4 两类模型中的 speedbump。
2. `extract` 选取分数达到 0.5 的采样点前 0.5 秒至后 0.25 秒的片段。每秒划分 6 个窗口，每个窗口优先保留路面最清晰的一帧。与上一张保留帧的路面 SSIM 达到 0.96 时跳过。
3. 在 `data/candidates/selected/images/` 中复核原分辨率 JPEG，剔除无法判读的图片，保留可确认无目标的道路图作为负样本。扫描模型可能漏掉整段目标。脚本不绘制检测框，也不生成标签。`selected/frames.csv` 记录视频路径、从 0 开始的帧号、时间和筛选指标。`nearby_hit_score` 是附近检测点的分数，不能当作每张图片的置信度。

已有扫描记录时可直接调整参数重新导出。为保护标注结果，请指定空目录。重新扫描时两个命令需用 `--scan` 指向同一个新 CSV。

```powershell
python scripts/extract_frames.py extract --conf 0.35 --fps 8 -o data/candidates/dense
```

## 批量预标注

在仓库根目录运行以下命令。第一个路径是输入图片目录，`-o` 指向新的输出目录。默认模型目录为 `weights/yolov4/`，可用 `--model-dir` 更换。请在该目录准备 Windows 版 Darknet 的 `darknet.exe`、运行所需的 DLL、`data/labels/`、`detector.cfg`、`detector.weights` 和 `obj.names`。类别文件的两行依次为 `person`、`speedbump`。配置、权重和类别文件也可分别通过 `--cfg`、`--weights`、`--names` 指定。

```powershell
python scripts/prelabel.py data/candidates/selected/images -o data/prelabel --conf 0.25
```

在 YOLO Label 中点击 **Open Files**，选择 `data/prelabel/images/` 和 `data/prelabel/classes.txt`。图片和同名 TXT 放在一起，原图不带框。脚本只保留预标注模型检出的减速带，把类别 1 转为 0。每行依次为类别编号、归一化中心横坐标、中心纵坐标、宽度、高度。

优先检查 `data/prelabel/review.csv` 中框数为 0 或最低置信度较低的图片。空 TXT 表示没有检出减速带，确认无目标时保留空文件，发现漏检时补框。清单记录的是初始预测，不会随人工修改更新。

脚本递归查找 JPG、JPEG、PNG 和 BMP，将图片复制到同一目录，文件主名中的点换成下划线。原路径见清单。遇到重名或非空输出目录时会停止，重新推理请换一个输出目录。

## 划分自采数据集

在仓库根目录运行以下命令。示例假设 `v001`、`v002`、`v003` 来自三个独立路段，分别用于训练、验证和测试。运行前请按实际文件名前缀替换示例参数。

```powershell
python scripts/check_labels.py data/relabel
python scripts/split_dataset.py --source data/relabel --val v002 --test v003
```

划分脚本读取 `data/relabel/` 中人工审查过的同名图片和 TXT，保留空标签，检查坐标与跨集合重复图片。脚本按文件名前缀分组，将副本、`dataset.yaml` 和 `manifest.csv` 写入 `datasets/speed_bump/`。重新划分时请用 `-o` 指定新目录。

`--val` 和 `--test` 均为必填项，可以列出多个视频前缀，其余视频用于训练。相邻视频若拍到同一减速带，应放入同一集合。
