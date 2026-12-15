# 相机标定与地面外参

供减速带几何测距、数据预处理和实时视频模块使用。在仓库根目录执行 `py -3.12 -m pip install -r requirements.txt` 安装标定依赖。以下结果使用 Python 3.12 和 OpenCV 4.13.0 复算。

## 内参与图像去畸变

[configs/camera.yaml](../configs/camera.yaml) 保存标定得到的 K、D。使用 OpenCV 针孔模型，D 的顺序为 `k1, k2, p1, p2, k3`。标定使用[棋盘格原图](../calibration/fixtures/chessboard/)中的 40 张 1920×1080 照片，棋盘格为 9 列 × 6 行内角点，方格边长 25 mm。程序用 `findChessboardCornersSB` 检测角点，再用 `calibrateCameraExtended` 拟合，原实验的整体重投影 RMS 为 0.6925 px。

原图主点为 (1010.77, 491.49) px。`principal_point_std_px` 记录 OpenCV 估计的 cx、cy 标准差，约为 0.66、0.96 px。40 张图的棋盘法线与光轴夹角约为 0.95°–56.41°，逐图 RMS 为 0.21–1.35 px。按文件名排序后按序号模 5 分组，每次去掉一组、用其余 32 张重拟合，cx 范围为 1007.46–1020.61 px，cy 为 487.45–494.85 px。子集间的波动大于单次拟合给出的标准差，保留完整数据拟合的主点，不强制居中。

采集端必须核对实际返回的 BGR 原始帧尺寸为 1920×1080。尺寸不匹配时 `undistort` 抛出 `ValueError`。输出画布同尺寸，左上角像素中心为 (0, 0)，u 向右、v 向下。去畸变后使用 P 和零畸变系数。缩放、裁剪、填边或稳像后的检测点须先恢复到对应的去畸变画布。

当前 P 由 `getOptimalNewCameraMatrix` 以 `alpha=0.5` 生成。原图底部中心 (960, 1079) 在旧设置 `alpha=0` 下映射到 (949.54, 1200.00)，超出画布。新设置将其映射到 (854.27, 1049.55)，保留了该处的近场视野。代价是目标在画面中缩小，边缘有黑边。`crop: false` 表示映射后不再裁剪 ROI，画布仍可能丢失部分边缘。黑边上的点以及接触位置被画面截断的检测框不能直接用于测距。

```python
from calibration.undistortion import undistort

rectified_frame = undistort(frame)
```

默认调用复用同一套 OpenCV 像素映射表。指定其他相机配置时，用 `Undistorter(path).undistort(frame)`，处理视频时在循环外构造一次实例。

```powershell
py -3.12 -m calibration.undistortion calibration/fixtures/ground/images/1.jpg outputs/1-rectified.jpg
py -3.12 -m calibration.intrinsic_calibration calibration/fixtures/chessboard --alpha 0.5 --output outputs/camera-refit.yaml
```

第一条命令用地面原图检查输出尺寸和砖缝直线度。第二条命令重新检测棋盘格并输出整体和逐张重投影误差。`--alpha` 范围为 [0, 1]。运行时读取配置中保存的 P，单改 YAML 的 alpha 不会更新映射。更换 P 后须重新生成去畸变图、复算外参和验证指标，并同步更新下游坐标示例。旧图上的像素不能直接套用新 P。

## 地面外参与测距接口

[configs/ground.yaml](../configs/ground.yaml) 由五个机位联合标定，每个机位有三张[地面标定原图](../calibration/fixtures/ground/images/)。[机位记录](../calibration/fixtures/ground/camera_positions_cm.txt) 中第 1–5 组各占一行，依次给出组号和光心垂足的两个现场坐标（厘米）。多行、缺行或组号重复都会报错。用 `(iy, ix) × 0.601 m` 减去换算为米的机位位置得到现场位移 (dx, dy)。第 1–2 组朝现场 +x 方向，局部 (X, Y) 为 (dy, dx)。第 3–5 组朝现场 +y 方向，局部 (X, Y) 为 (−dx, dy)。

**一次观测**是 [corners.csv](../calibration/fixtures/ground/corners.csv) 中一张照片上一个纸片中心的原图像素及其对应的地面坐标。同一机位的同一测点在三张照片中各标注一次，就有三次观测。570 次实测中，39 次去畸变后超出画布，其余 531 次的回投原图误差均小于 0.01 px。按 `(group, ix, iy)` 去重后有 178 个机位与网格点组合。

固定光心高度 0.8633 m，拟合共享旋转。按机位和同一测点的重复次数分配权重，避免照片中测点较多的机位主导拟合。残差同时包含 X、Y 和地面直线距离误差，使径向误差获得额外权重。使用 `soft_l1` 降低异常值影响。

- 地面坐标原点为相机光心垂足。当前安装下，支架前端中心在允许误差内与该点重合（`support_front_center_assumed_at_origin: true`）。测距输出与真值采集均使用此原点，无需平移。+X 向右，+Y 沿名义前进方向，+Z 向上。
- OpenCV 相机坐标系原点为光心。+X 向右，+Y 向下，+Z 沿光轴向前。
- 使用列向量，`X_cam = R @ X_ground + t`。长度单位为米，`t = -R @ [0, 0, 0.8633]`。
- 地面 `Z = 0` 时，`H = P @ [R[:, 0], R[:, 1], t]`。将 `inv(H)` 乘以去畸变像素 `[u, v, 1]`，再除以结果第三分量，即得到地面坐标 `(X, Y)`。Y 为前向距离，`hypot(X, Y)` 为从光心垂足计算的地面水平距离。

```python
import numpy as np
from calibration.extrinsic_calibration import load_ground
from calibration.undistortion import load_camera

camera = load_camera()
ground = load_ground()
H = ground.ground_to_rectified_homography(camera)
ray = np.linalg.solve(H, [960, 900, 1])
X, Y = ray[:2] / ray[2]
print(X, Y)  # 约 0.2342, 1.5231，单位 m
```

反投影限于相机前方的平面接触点，应避开地平线与外推区域。有效观测的参考直线距离约为 **1.22–6.09 m**。原图底部中心对应约 1.10 m 的前向距离，仅代表几何视野边界。使用条件为相机刚性固定、安装高度和姿态一致、路面近似水平。

## 按机位留出验证

每次用四个机位拟合，在剩余一个机位验证。合并五轮留出预测，逐次观测统计估计值减参考值的误差。下表单位为厘米，配置文件中为米。结果仅覆盖地面标定点，不包含目标检测和跟踪误差。

| 测量量 | 平均偏差 | MAE | RMSE |
| --- | ---: | ---: | ---: |
| 横向 X | +0.26 | 4.11 | 5.69 |
| 前向 Y | +2.34 | 4.90 | 6.40 |
| 地面直线距离 | +0.09 | 4.20 | 5.69 |

按参考地面直线距离分段，区间左闭右开。

| 距离（m） | 观测次数 | X MAE（cm） | Y MAE（cm） | 直线距离 MAE（cm） |
| --- | ---: | ---: | ---: | ---: |
| 1–2 | 105 | 1.70 | 3.05 | 2.12 |
| 2–3 | 144 | 3.77 | 3.88 | 2.47 |
| 3–4 | 182 | 5.12 | 5.64 | 5.27 |
| 4–5 | 68 | 6.50 | 5.41 | 5.97 |
| 5–7 | 32 | 2.69 | 10.34 | 8.91 |

在新旧画布共有的 483 次观测上，前向 MAE 从 4.624 cm 变为 4.625 cm。新画布额外纳入 48 次观测，其前向 MAE 为 7.70 cm。扩大覆盖后应同时关注边缘点和远距离误差。

```powershell
py -3.12 -m calibration.extrinsic_calibration calibration/fixtures/ground/corners.csv calibration/fixtures/ground/camera_positions_cm.txt --output outputs/ground-refit.yaml
py -3.12 -m unittest discover -s tests -p test_calibration.py
```

第一条命令默认使用仓库中的相机配置。若要验证上文重新生成的配置，追加 `--camera outputs/camera-refit.yaml`。第二条命令检查仓库配置、样例反投影、机位输入和验证统计。
