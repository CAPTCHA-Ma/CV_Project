# 基于单目视觉的减速带检测与距离测量系统

项目计划使用 OpenCV 采集单目视频并对图像去畸变，再用 YOLO26n 检测减速带。以检测框底边中点近似减速带与地面的接触点，通过逆单应性变换计算它相对支架前端的前向距离和地面直线距离，单位为米。

当前 `main.py` 使用模拟检测结果验证标定、去畸变、接触点提取和几何测距。真实模型可通过独立入口运行，详见[检测与评估](docs/detection.md)。

## 快速开始

```bash
pip install -r requirements.txt
```

模拟模式（不需要相机，用合成帧和 `configs/system.yaml` 里的假检测跑通整条链路）：

```bash
python main.py
```

相机模式（按 `run.image_size_wh` 设置分辨率，读不到配置分辨率时直接报错）：

```bash
python main.py --mode camera
```

| 参数 | 说明 |
| --- | --- |
| `--config PATH` | 系统配置文件，默认 `configs/system.yaml` |
| `--mode camera\|simulate` | 覆盖 `run.mode` |
| `--source SRC` | 覆盖 `camera.source`，`0` 为默认摄像头，也可填视频文件路径 |
| `--max-frames N` | 覆盖 `run.max_frames`，`0` 表示不限帧数 |
| `--no-display` | 不弹窗，用于无人值守运行和 CI |

运行时配置都在 [configs/system.yaml](configs/system.yaml)：相机来源、采集分辨率、运行模式、接触点方法、最大测距范围。标定参数在 `configs/camera.yaml` 和 `configs/ground.yaml`，两者分辨率必须一致。

测试：

```bash
python -m pytest tests
```

## 实拍视频检测

安装适配设备的 PyTorch 和检测依赖，将单类权重放入 `weights/best.pt`。下例使用已标定相机的原始视频，开启历史帧关联并显示前向距离。已校正视频请改用 `--rectified` 并去掉 `--measure`。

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
