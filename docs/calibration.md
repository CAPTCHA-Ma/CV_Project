# 相机标定与地面外参

供减速带几何测距、数据预处理和实时视频模块使用。以下命令在仓库根目录运行，使用 Python 3.12、NumPy、OpenCV 和 PyYAML。重算地面外参另需 SciPy。

## 内参与图像去畸变

[configs/camera.yaml](../configs/camera.yaml) 保存标定得到的 K、D。使用 OpenCV 针孔模型，D 的顺序为 `k1, k2, p1, p2, k3`。标定使用[棋盘格原图](../calibration/fixtures/chessboard/)中的 40 张 1920×1080 照片，棋盘格为 9 列 × 6 行内角点，方格边长 25 mm。程序用 `findChessboardCornersSB` 检测角点，再用 `calibrateCameraExtended` 拟合，原实验的整体重投影 RMS 为 0.6925 px。

去畸变使用 `rectification.P`，它由 OpenCV 的 `getOptimalNewCameraMatrix(alpha=0)` 计算，数值与 K 在浮点精度内一致。输出保留 1920×1080 画布，左上角像素中心为 (0, 0)，u 向右、v 向下。去畸变后使用 P 和零畸变系数。输入要求是该分辨率下的原始帧，缩放、裁剪、填边或稳像后的检测点须先恢复到对应的去畸变画布。

```python
from calibration.undistortion import undistort

rectified_frame = undistort(frame)
```

默认调用复用同一套 OpenCV 像素映射表。指定其他相机配置时，用 `Undistorter(path).undistort(frame)`，处理视频时在循环外构造一次实例。

```powershell
py -3.12 -m calibration.undistortion calibration/fixtures/ground/images/1.jpg outputs/1-rectified.jpg
py -3.12 -m calibration.intrinsic_calibration calibration/fixtures/chessboard --output outputs/camera-refit.yaml
```

第一条命令用一张地面标定原图生成去畸变图，可检查输出分辨率和砖缝、警示线等直线的弯曲变化。第二条命令重新检测棋盘格，并输出整体和逐张重投影误差。

## 地面外参与测距接口

[configs/ground.yaml](../configs/ground.yaml) 由五个机位联合标定，每个机位有三张[地面标定原图](../calibration/fixtures/ground/images/)。程序读取 [corners.csv](../calibration/fixtures/ground/corners.csv) 中实测的原图纸片中心，以及 [camera_positions_cm.txt](../calibration/fixtures/ground/camera_positions_cm.txt) 中按组记录的光心垂足位置，按 0.601 m 砖格间距得到地面点。CSV 的 `image` 列与原图文件名对应。程序用本次相机模型去畸变，筛出反投影误差小于 0.01 px 且位于去畸变画布内的 483 个观测。拟合固定光心高度 0.8633 m，等权利用各机位，以地面位置和地面水平距离的残差估计共享旋转。按机位整组留出验证的水平距离 MAE 为 4.31 cm，RMSE 为 5.88 cm。参考距离来自现场位置记录及砖格间距。

- 地面坐标系原点为相机光心在地面上的垂足。+X 向右，+Y 沿名义前进方向，+Z 向上。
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
print(X, Y)  # 约 0.0029, 1.9564，单位 m
```

反投影限于相机前方的平面接触点，应避开地平线与外推区域。参与拟合的地面观测参考距离约为 1.37–6.09 m。使用条件为相机刚性固定、安装高度和姿态一致、路面近似水平。若业务以支架前端中心为原点，需另测该点相对于光心垂足的地面位移，在同轴情况下从地面坐标中减去该位移。

```powershell
py -3.12 -m calibration.extrinsic_calibration calibration/fixtures/ground/corners.csv calibration/fixtures/ground/camera_positions_cm.txt --output outputs/ground-refit.yaml
```

该命令使用本仓库的相机配置复算 R、t，并输出留出验证指标。外参复算从实测像素坐标开始，原图可用于逐点核对标注。
