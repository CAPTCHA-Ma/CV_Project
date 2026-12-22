# 模块接口约定

本文档定义各模块之间的数据契约。任何模块的实现变更都不得改变这里定义的返回结构；需要变更时先在 Issue 中讨论。

坐标与标定参数的物理含义见 [calibration.md](calibration.md)，模块划分与执行顺序见 [architecture.md](architecture.md)。

## 全局约定

| 项       | 约定                                                             |
| -------- | ---------------------------------------------------------------- |
| 图像格式 | BGR，`numpy.ndarray`，`dtype=uint8`，形状 `(H, W, 3)`            |
| 图像尺寸 | 1920×1080，与 `configs/camera.yaml` 的 `image_size_wh` 一致      |
| 像素坐标 | `(u, v)`，`u` 向右、`v` 向下，左上角像素中心为 `(0, 0)`，`float` |
| 检测框   | `(xmin, ymin, xmax, ymax)`，去畸变图像坐标系，`float`            |
| 地面坐标 | `(X, Y)`，单位米。`+X` 向右、`+Y` 向前、原点为相机光心垂足       |
| 距离     | 单位米，`float`                                                  |
| 类别名   | `speed_bump`，`class_id = 0`                                     |

像素坐标统一用 `float` 而非 `int`。亚像素精度对远距离测距有意义——`v` 差 1 px 在 6 m 处对应 6.4 cm 距离差。

## 无效状态的表示

这是全套接口里最需要统一的约定。**测距链路中的任何环节都可能无法给出可靠结果**，此时必须显式返回无效，不能返回一个看似合理的数值。

统一使用 `None` 表示无效，不使用 `NaN`、`-1` 或异常。理由：

- `NaN` 参与算术会静默传播，容易在可视化阶段才暴露
- `-1` 与合法坐标难以区分
- 异常会打断整帧处理，而单帧中某个目标无效不应影响其他目标

调用方必须显式判断 `is None`。各环节的具体无效条件见下文。

**为什么不用 `{"valid": False}`**：增加了一层解包，且容易写出 `if result:` 这类把空字典、零值混淆的判断。`None` 是唯一的假值，语义最清晰。

## ① read_frame

```python
def read_frame() -> np.ndarray | None
```

| 项       | 内容                                                |
| -------- | --------------------------------------------------- |
| 输入     | 无（内部持有已打开的相机或视频源）                  |
| 输出     | BGR 帧，形状 `(1080, 1920, 3)`；读帧失败返回 `None` |
| 无效条件 | 设备断开、读帧超时、视频结束                        |

返回 `None` 时调用方应决定是重试还是结束循环。**不抛异常**，因为读帧失败是运行时的正常情况（视频播完）。

## ② undistort

```python
def undistort(frame: np.ndarray) -> np.ndarray
```

| 项   | 内容                                                           |
| ---- | -------------------------------------------------------------- |
| 输入 | 原始 BGR 帧，尺寸必须为 1920×1080                              |
| 输出 | 去畸变帧，形状与输入相同                                       |
| 异常 | 尺寸不匹配时抛 `ValueError`；`frame is None` 时抛 `ValueError` |

尺寸不匹配**刻意抛异常**而不是自动缩放。缩放会让测距产生系统性偏差且难以察觉。采集端必须把相机配置成 1920×1080（#6）。

去畸变画布含黑边：中心列 `v ≤ 72` 和 `v ≥ 1052` 没有图像数据（见 #13）。黑边像素的测距必须判为无效。

### 可选的实时稳像

模型推理前可在去畸变画布上施加动态网格补偿。`bbox` 始终相对于传给检测器的画面，`contact` 与该画面对齐。开启稳像时由视频入口保留逐帧逆采样场，记录 `calibrated_contact`，只将这个点送入 `pixel_to_ground`。关闭时两种坐标相同。详见[稳像与测距](detection.md#实时稳像与坐标)。

## ③ detect

```python
def detect(frame: np.ndarray) -> list[dict]
```

返回列表，每个元素：

```python
{
    "class_id": 0,                    # int
    "class_name": "speed_bump",       # str
    "confidence": 0.96,               # float, 0..1
    "bbox": (xmin, ymin, xmax, ymax), # tuple[float, float, float, float]
}
```

| 项       | 内容                                               |
| -------- | -------------------------------------------------- |
| 输入     | 去畸变 BGR 帧                                      |
| 输出     | 检测列表；无检测时返回 `[]`（空列表，不是 `None`） |
| 无效条件 | 无检测                                             |

**关键约束**：`bbox` 必须映射回检测器输入画布的坐标系，**不能**是模型缩放或填充后的坐标。YOLO 内部会把 1920×1080 letterbox 到 640×640，必须还原。

`bbox` 可能超出图像边界（模型对贴边目标的输出）。`extract_contact_point` 负责处理这种情况。

## ④ extract_contact_point

```python
def extract_contact_point(frame: np.ndarray, bbox: tuple, method: str = "p0") -> tuple[float, float] | None
```

| 项       | 内容                                   |
| -------- | -------------------------------------- |
| 输入     | 去畸变帧、`xyxy` 检测框                |
| 输出     | 接触点 `(u, v)`；无法确定时返回 `None` |
| 无效条件 | 见下                                   |

P0 实现取检测框底边中点：`u = (xmin + xmax) / 2`，`v = ymax`。以下情况返回 `None`：

- `bbox` 退化（`xmax <= xmin` 或 `ymax <= ymin`）、格式错误或含非有限值
- `bbox` 不完全在画布内（含超出边界的截断框，如 `xmax = 2000`）
- **接触位置被图像边界截断**：`ymax` 落在画布最后一行附近，无法确认减速带底部是否完整可见。当前留 2 px 余量
- 接触点落在去畸变黑边区域内

可选参数 `method` 默认 `"p0"`（仅底边中点）；`method="center"` 使用检测框对角线交点（框中心，供实地对比）；`method="p1"` 启用前缘精定位（实现见 `detection/contact_point.py`）。P1 定位失败时**回退到 P0**，不返回 `None`（除非 P0 本身也无效）。该回退策略已确认。

**为什么必须降到地面而不能用检测框中心**：减速带有高度，框中心落在凸起表面，不满足 `Z = 0` 的地面约束。实测一个高 70 px 的检测框，中心 `v = 755` 对应 `Y = 2.474 m`，底边 `v = 790` 对应 `Y = 2.148 m`，相差 **0.326 m**。这个偏差会随减速带高度和观测距离变化，无法用常数补偿，所以必须在几何上先降到地面接触点再测距。

## ⑤ pixel_to_ground

```python
def pixel_to_ground(u: float, v: float) -> tuple[float, float] | None
```

| 项       | 内容                                     |
| -------- | ---------------------------------------- |
| 输入     | 去畸变图像像素坐标                       |
| 输出     | 地面坐标 `(X, Y)`，米；无效时返回 `None` |
| 无效条件 | 见下                                     |

逆单应性变换对任意像素都能算出数值，**即使那个像素没有图像数据或在地平线上方**。因此必须显式判定：

| 条件                   | 判据                                    | 说明                                      |
| ---------------------- | --------------------------------------- | ----------------------------------------- |
| 像素在画布外           | `not (0 <= u < 1920 and 0 <= v < 1080)` |                                           |
| 像素在黑边区           | 按实际有效区域判定                      | 见 #13，边界随 `alpha` 变化，应由配置推导 |
| 射线与地面平行         | 齐次分母接近 0                          | 当前配置下不会触发，但换相机后可能        |
| 目标在地平线上方或后方 | `Y <= 0`                                | **最可靠的判据**                          |
| 超出有效测量范围       | `Y > MAX_RANGE`                         | `MAX_RANGE = 10.0`（已确认）              |

`Y <= 0` 是核心判据。当前配置地平线在 `v ≈ 527.9`，`v` 小于该值会得到 `Y < 0`。但仅靠这个判据**远远不够**，有两类像素会绕过它：

**第一类：黑边像素。** 底部黑边 `v = 1075` 会算出 `Y = 1.047`，完全落在合理区间。实测在 4 px 采样下有 592 个像素同时满足「`Y` 在 1–10 m 内」和「像素没有图像数据」，它们给出的假距离集中在 `Y = 1.03–1.10 m`。这些值看起来完全正常，不会触发任何异常，正是 #13 要求拦截的。

**第二类：越界像素。** 检测框超出画布时（如 `u = 1900` 配 `xmax = 2000`），`u` 超出后仍能算出 `Y = 1.138`。`extract_contact_point` 应在此之前就判为无效，但 `pixel_to_ground` 作为独立接口也需要自保。

`MAX_RANGE` 的依据：地平线附近 1 px 的像素误差会放大成巨大的距离误差。实测灵敏度：

| 距离 | 1 px 像素误差导致的距离误差 | 相对标定精度（4.3 cm） |
| ---: | --------------------------: | ---------------------: |
|  2 m |                      0.7 cm |                 0.2 倍 |
|  4 m |                      2.8 cm |                 0.7 倍 |
|  6 m |                      6.4 cm |                 1.5 倍 |
| 10 m |                     17.8 cm |                 4.1 倍 |
| 20 m |                     71.4 cm |                16.6 倍 |

10 m 处单像素误差已是标定精度的 4 倍，几何误差开始主导；到 20 m 完全失去意义。因此 `MAX_RANGE = 10.0` 已确认为默认值，应可在 `configs/system.yaml` 配置。

注意 `v = 528`（地平线下方 0.1 px）会算出 `Y = +3871 m`，`v = 530` 算出 `Y = 259 m`。这类值必然被 `MAX_RANGE` 拦下，说明该判据确实必要。

## ⑥ calculate_distance

```python
def calculate_distance(ground: tuple[float, float]) -> dict | None
```

| 项       | 内容                    |
| -------- | ----------------------- |
| 输入     | 地面坐标 `(X, Y)`       |
| 输出     | 见下；无效时返回 `None` |
| 无效条件 | `Y <= 0`                |

```python
{
    "forward": 1.5231,   # float, 前向距离 = Y
    "ground": 1.5410,    # float, 地面直线距离 = hypot(X, Y)
    "lateral": 0.2342,   # float, 横向偏移 = X
}
```

三个值的关系恒为 `ground² == forward² + lateral²`，测试中应校验。

`forward` 是主要展示量，`ground` 是 #10 实验的真值对比量，`lateral` 用于判断减速带是否在行进方向上。

## ⑦ associate / filter

```python
def associate(detections: list[dict]) -> list[dict]
def filter_distance(track_id: int, distance: dict) -> dict
```

`associate` 为每个检测分配 `track_id`（`int`），输出在原检测字典上增加 `track_id` 字段。`filter_distance` 按 `track_id` 维护独立的滤波状态，返回滤波后的 `distance` 字典。

| 项       | 内容                                                             |
| -------- | ---------------------------------------------------------------- |
| 无效输入 | `distance is None` 时**不更新**该目标的滤波状态，直接返回 `None` |
| 目标消失 | 超过 `max_age` 帧未更新后清除状态                                |

**关键约束**：不同目标的滤波状态必须独立。若多个减速带同时存在，共用滤波器会导致距离跳变。

## ⑧ render

```python
def render(frame: np.ndarray, results: list[dict]) -> np.ndarray
```

| 项   | 内容                     |
| ---- | ------------------------ |
| 输入 | 去畸变帧、结果列表       |
| 输出 | 绘制后的帧（可就地修改） |

每个结果包含检测框、接触点、距离字典（可能为 `None`）和 FPS。**无效距离必须显式显示**（如 `"distance: invalid"`），不能省略不画——静默不显示会让观察者以为没检测到。

## 完整调用示例

以下为单帧处理，对应 [architecture.md](architecture.md) 的 ①–⑧：

```python
from calibration.undistortion import undistort
from measurement.distance import calculate_distance
from measurement.homography import pixel_to_ground

frame = read_frame()                    # ①
if frame is None:
    return

frame = undistort(frame)                # ②
detections = detect(frame)              # ③

results = []
for det in detections:
    point = extract_contact_point(frame, det["bbox"])          # ④
    if point is None:
        results.append({**det, "contact": None, "distance": None})
        continue

    ground = pixel_to_ground(*point)                           # ⑤
    if ground is None:
        results.append({**det, "contact": point, "distance": None})
        continue

    distance = calculate_distance(ground)                      # ⑥
    results.append({**det, "contact": point, "distance": distance})

# ⑦ 关联与滤波（#9 接入）
# ⑧ render(frame, results)
```

示例中一个目标的无效不影响其他目标，这是 ④⑤⑥ 返回 `None` 而非抛异常的原因。

## 一帧数据的完整示例

用当前标定参数（`configs/camera.yaml`、`configs/ground.yaml`）实算，可作为单元测试的期望值：

**输入**：去畸变帧中的一个减速带检测框

```python
bbox = (700.0, 720.0, 1220.0, 790.0)
```

**④ 接触点**：`u = (700 + 1220) / 2 = 960.0`，`v = 790.0`

**⑤ 地面坐标**：`pixel_to_ground(960.0, 790.0)` → `(0.327, 2.148)`

**⑥ 距离**：

```python
{"forward": 2.148, "ground": 2.173, "lateral": 0.327}
```

校验：`2.173² ≈ 2.148² + 0.327²`

**无效示例**：

| 输入                             | 结果   | 原因                                 |
| -------------------------------- | ------ | ------------------------------------ |
| `bbox = (800, 400, 1100, 450)`   | `None` | 接触点 `v=450` 在地平线上方，`Y < 0` |
| `bbox = (800, 1055, 1100, 1075)` | `None` | 接触点落在底部黑边                   |
| `bbox = (1800, 900, 2000, 1000)` | `None` | 检测框超出画布，接触点被截断         |

第三条在当前实现中会返回 `(1.963, 1.138)` —— 一个看似合理的值，实际是错误的外推。这正是 #13 要求修复的问题。

## 变更流程

修改任何返回结构前：

1. 在对应 Issue 中说明变更内容和原因
2. 确认下游模块（见 [architecture.md](architecture.md) 依赖图）的负责人已知晓
3. 同步更新本文档和受影响的测试

返回类型的变更会破坏下游，即使看起来只是加了一个字段。
