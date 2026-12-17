# 系统架构与数据流

本文档定义模块划分、职责边界和依赖关系，供相机采集、检测测距、系统集成三个方向并行开发。坐标与标定参数的约定见 [calibration.md](calibration.md)，各接口的输入输出见 [interface.md](interface.md)。

## 处理流程

单帧数据从相机到输出的完整路径。括号内为负责模块和对应 Issue。

```text
    原始 BGR 帧 (1920×1080)
          │
          │  ① read_frame()            camera/          #6
          ▼
    原始 BGR 帧
          │
          │  ② undistort()             calibration/     #1 ✓
          ▼
    去畸变帧 (1920×1080, 含黑边)
          │
          │  ③ detect()                detection/       #8
          ▼
    检测列表 [{class, confidence, bbox_xyxy}]
          │
          │  ④ extract_contact_point() detection/       #7
          ▼
    接触点 [(u, v) 或 无效]
          │
          │  ⑤ pixel_to_ground()       measurement/     #4
          ▼
    地面坐标 [(X, Y) 或 无效]
          │
          │  ⑥ calculate_distance()    measurement/     #4
          ▼
    距离结果 [{forward, ground, lateral} 或 无效]
          │
          ├──⑦ associate() / filter()  tracking/        #9
          │        │
          │        ▼
          │   滤波后距离
          │        │
          ▼        ▼
    ⑧ render()                    visualization/       #9
          │
          ▼
    显示画面 + 实验记录
```

①–⑥ 是每帧必须执行的串行链路。⑦⑧ 在多个目标存在时按目标循环。

## 模块职责

| 模块 | 职责 | 不负责 | Issue |
| --- | --- | --- | --- |
| `camera/` | 打开设备、设置分辨率、读取 BGR 帧、释放设备 | 去畸变、检测 | #6 |
| `calibration/` | 内参、畸变、地面外参的加载与校验；去畸变 | 测距计算 | #1 ✓ |
| `detection/` | YOLO 推理；从检测框提取接触点 | 坐标变换、距离计算 | #8 #7 |
| `measurement/` | 像素到地面坐标的几何变换；距离计算；有效性判定 | 检测、滤波、绘制 | #4 |
| `tracking/` | 多目标关联；按目标 ID 独立滤波 | 检测、几何计算 | #9 |
| `visualization/` | 绘制检测框、接触点、距离、FPS | 任何计算 | #9 |
| `training/` `scripts/` | 数据集构建、模型训练与验证 | 运行时逻辑 | #5 #8 |
| `experiments/` | 静态/动态测量实验、误差统计 | 运行时逻辑 | #4 #10 |

**职责边界的判定标准**：一个模块只处理自己定义的数据类型。`measurement/` 不 import `detection/`，只接收 `(u, v)` 像素坐标。这样几何模块可以脱离 YOLO 单独测试（#4 的手动选点验证正是依赖这一点）。

## 模块依赖

```text
        calibration/  (无内部依赖，仅依赖 configs/)
             ▲
             │ 读取 K, D, P, R, t
    ┌────────┴────────┐
    │                 │
detection/        measurement/
    │                 │
    └────────┬────────┘
             │
        tracking/
             │
      visualization/
```

依赖是单向的：下游可以 import 上游，反之不行。`calibration/` 不 import 任何项目模块，这是它能被所有方向复用的前提。

## 每帧的执行顺序

顺序不可调换，原因如下：

1. **先去畸变再检测**。模型训练用的就是去畸变图（见 [dataset 规范](../基于单目视觉的减速带检测与距离测量系统.md) §4.2）。若检测带畸变帧，训练与推理的输入分布不一致。`detect()` 返回的 `bbox` 必须已经是去畸变图像坐标系下的坐标。

2. **先去畸变再测距**。`P` 是去畸变画布对应的内参，`R`、`t` 是在该画布上拟合的。对原始帧像素直接用 `H` 会得到错误的距离。

3. **接触点提取在检测之后、测距之前**。检测框本身不能用于测距——减速带有高度，框中心落在凸起表面，不满足 `Z=0` 的地面约束。必须先降到底边或前缘。

4. **滤波在测距之后**。滤波的对象是米制距离，不是像素。

## 三个并行方向

三个方向通过 [interface.md](interface.md) 的契约解耦，可以同时开工：

| 方向 | 负责 | 模块 | 可独立验证的方式 |
| --- | --- | --- | --- |
| 采集与集成 | muMukefu | `camera/` `tracking/` `visualization/` `main.py` | 用模拟检测结果跑通完整循环 |
| 检测与数据 | CAPTCHA-Ma | `scripts/` `training/` `detection/detector.py` | 在去畸变图上独立推理 |
| 标定与测距 | uo10 | `calibration/` `measurement/` `detection/contact_point.py` | 鼠标选点，卷尺验证 |

**并行开发的关键约束**：任何人都不要修改别人模块的返回类型。需要变更接口时先在 Issue 里讨论，因为下游可能已经在用。

## 模拟模式

`main.py` 应支持模拟模式（#6），用假数据替代 ①③④⑤⑥ 的真实实现，先跑通 ⑦⑧ 和整个循环。模拟数据必须符合 [interface.md](interface.md) 定义的结构，包括无效状态。这样真实模块接入时只需替换实现，不需要改主循环。

## 目录与配置

| 配置 | 内容 | 负责 |
| --- | --- | --- |
| `configs/camera.yaml` | K、D、P、去畸变画布尺寸 | #1 ✓ |
| `configs/ground.yaml` | R、t、地面原点与轴向、光心高度 | #1 ✓ |
| `configs/system.yaml` | 相机来源、采集分辨率、运行模式、模型路径 | #6 |

运行时的分辨率必须与 `camera.yaml` 的 `image_size_wh` 一致（当前 1920×1080）。`undistort()` 对不匹配的帧直接抛出 `ValueError`，这是刻意的——静默缩放会导致测距系统性偏差。
