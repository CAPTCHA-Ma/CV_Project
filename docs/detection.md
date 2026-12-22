# 减速带检测与评估

## 使用检测器

在仓库根目录运行。安装与设备兼容的 PyTorch 后，执行 `python -m pip install -r requirements-detection.txt`。推理和评估实测环境为 Python 3.14、PyTorch 2.9.1+cu128、Ultralytics 8.4.236、NumPy 2.3.5、OpenCV 5.1.0、RTX 4070 SUPER。完整标定回归使用 Python 3.12 和 OpenCV 4.13，OpenCV 5 缺少标定脚本使用的 `undistortPointsIter`。

从组内共享目录的 `weights/` 获取单类检测权重，放到仓库的 `weights/best.pt`，或在 [检测配置](../configs/detection.yaml) 中设置路径。权重、数据和日志不进 Git。以下命令使用独立检测入口。首个参数可为摄像头编号或文件路径，默认每帧按相机配置去畸变一次。只在使用对应相机、安装姿态和原始分辨率时启用测距。

~~~powershell
python -m detection.video 0 --display --measure --temporal
python -m detection.video raw.mp4 --measure --output outputs/measured.mp4
python -m detection.video stabilized.mp4 --rectified --temporal --lookahead 2 --output outputs/preview.mp4
~~~

- 每行输出一个 JSON 对象，包含零基帧号、检测耗时和结果列表。`--measure` 使用框底边中点，叠加前向距离，超出有效区域或测距范围显示 invalid。按 Q 或 Esc 退出显示。默认不打开窗口，不保存视频。
- 已去畸变或经网格稳像的视频用 `--rectified`，避免重复校正。离线网格稳像会改变像素与地面位置的对应关系，示例入口禁止直接在这种输入上测距。测距请使用原始相机视频。
- `--weights`、`--device`、`--imgsz`、`--conf` 可覆盖命令行默认值。无需 GPU 时用 `--device cpu`。脚本不会自行下载检测权重。
- 主程序使用 `configs/system.yaml` 选择输入和检测来源，独立入口直接加载检测权重。

## 实时稳像与坐标

从仓库根目录运行集成入口。默认配置仍可在无相机、无权重时运行模拟示例。使用真实相机或未经校正的原始视频时，请显式选择模型并取消默认的五帧限制。

~~~powershell
python main.py --mode camera --detection model --source 0 --max-frames 0
python main.py --mode camera --detection model --source raw.mp4 --max-frames 0 --no-stabilize
~~~

1. 实时主程序在 `configs/system.yaml` 的 `pipeline.stabilize` 为 true 时对模型输入稳像。独立入口 `python -m detection.video` 对原始输入默认开启，对 `--rectified` 默认关闭，防止已稳像视频被重复处理。两个入口都接受 `--stabilize` 和 `--no-stabilize`。模拟检测不启用稳像。
2. 顺序为原始帧、全幅去畸变、网格稳像、YOLO、接触点映射、几何测距。将画面缩小后分区选角点，以正反光流筛掉不可靠匹配，拟合局部运动网格。每帧累积并衰减位移，限制位移和梯度，越界填黑，不固定裁剪。首帧、尺寸突变、明显切镜或光流不足时清空位移并使用当前去畸变帧。实时补偿只依赖历史，单个后台线程顺序预处理下一帧，当前帧无需等待后帧。检测器的 `--temporal` 和 `--lookahead` 是独立功能。
3. 检测框、目标关联和渲染使用稳定画面。框底边中点按同一帧的逆采样网格映射回去畸变画布，再用地面标定测距。前缘精定位使用映射后的原图区域，显示点再映射回稳定画面。触及无效区的测距点返回无效。稳像能抑制图像抖动，无法恢复相机发生俯仰时的真实外参。
4. 实时 CSV 的 `contact_u/v` 和独立入口 JSON 的 `contact` 是显示坐标，`calibrated_u/v` 和 `calibrated_contact` 是用于测距的坐标。`stabilize_ms` 单独统计稳像开销。集成入口的 `total_ms` 包含预处理到渲染的等待时间，预处理与推理可重叠，吞吐量应根据连续输出的时间间隔统计。

## 接口与时间对齐

~~~python
from detection.detector import detect

# frame 是已校正的 uint8 BGR 帧
for item in detect(frame):
    print(item["bbox"], item["confidence"])
~~~

单独调用 `detect` 时只处理传入的图像，稳像由视频入口负责。模块级 `detect` 首次调用读取 `configs/detection.yaml` 并加载一次权重。返回值遵循 [检测接口](interface.md)，无目标返回空列表。只接受类别 0 为 `speed_bump` 的单类模型。Ultralytics 将结果映射回输入画布，直接取像素坐标 xyxy，无需再乘缩放系数。处理不同视频流时请各自创建 Detector，避免共享时序状态。模块级调用切换视频时可用 `default_detector().reset()` 清空历史。

~~~python
from detection.detector import Detector

model = Detector("weights/best.pt", temporal=True, conf=0.25, low=0.10, max_gap=3)
for index, image, boxes, elapsed_ms in model.stream(rectified_frames, lookahead=2):
    # 接触点必须基于此处返回的 image 和 boxes 计算
    print(index, len(boxes))
~~~

单帧为默认模式。实时历史关联可在 YAML 中开启 `temporal`，或调用 `Detector(temporal=True).detect(frame)`。实例和命令行使用各自的显式参数，YAML 只配置模块级入口。关联逻辑如下。

1. 模型以低阈值 0.10 提取当帧候选。先匹配至少 0.25 的强框，再将未使用的历史轨迹与弱框做一对一匹配。用匀速预测、中心偏移、宽度比及 IoU 联合判断，以适应细长目标上下抖动。
2. 两个分开的同排候选被宽框覆盖时优先保留分框。上一帧两个独立目标突然变为跨越间隙的宽框时暂时抑制该框。弱框不能自行建立轨迹，连续弱检和漏检的支持窗口默认为 3 帧。返回当前观测的置信度和位置，完全漏检时不外推测距框。
3. 对实时输入，历史模式不等待后帧。离线处理或允许延迟时，可将稳像输出的帧迭代器传给 `stream`。它只对每帧推理一次，缓存有限的图像和候选，反向匹配后帧以确认较早的弱框。前视不超过 max_gap，视频结束冲刷尾帧。30 fps 前视 2 帧增加约 67 ms 等待，另计稳像缓冲与计算时间。尺寸改变、明显切镜和新流会重置历史，主动跳转时应手动重置。
4. 检测器不分配业务目标 ID，不滤波距离。集成层负责连续目标的标识和距离平滑。

## 训练与复现

使用单类外部数据，训练 5361 张，其中 216 张空标签，独立序列验证 290 张。训练集包括 3361 张来源图片、1200 张双目标裁剪、800 张道路视野裁剪。使用 YOLO26n 预训练模型、960 输入、批量 8、AdamW、初始学习率 0.001、Mosaic 0.5、最后 15 轮关闭 Mosaic、随机种子 42、最多 100 轮、早停耐心值 25。训练数据不包含自采图。本次实验前 3 轮使用 4 个加载进程，因内存不足从检查点改用 0 个加载进程，脚本默认采用后者。重跑数值可能有差异。

~~~powershell
python training/train.py --data datasets/external/dataset.yaml --weights weights/yolo26n.pt --skip-test
python training/validate.py --data datasets/external/dataset.yaml --weights weights/best.pt --split val
python training/validate.py --data datasets/speed_bump/dataset.yaml --weights weights/best.pt --split test --batch 2 --device 0
~~~

训练输出位于 `runs/detect/`。中断恢复用 `--resume <last.pt> --skip-test`。外部配置只有 train 和 val，评估自采数据要改用独立的 test 配置。仅在确定模型后使用测试集。标准验证结果包含检测曲线和指标 JSON。

### 固定权重检测结果

本次记录取自训练过程中外部验证集选出的第 46 轮权重快照，SHA-256 为 `4228e6df9ac6665c4cb9f890350e1e39c35950d6340cc94579d1b14e7fa34b09`。后续训练可能刷新 best.pt，复查时先核对指纹。外部验证集 mAP50 为 76.48%，mAP50–95 为 44.27%。以下为自采独立测试集的结果，使用 3 个留出视频的 128 张复核图片，含 160 个框，32 张负样本，64 张双目标图。

| 单帧标准验证 | Precision | Recall | F1 | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|---:|
| JPEG 测试集 | 55.71% | 51.88% | 53.72% | 49.94% | 15.37% |

标准验证按 Ultralytics 的置信度扫描计算指标。验证器报告平均预处理 0.4 ms、网络前向 5.0 ms、后处理 1.5 ms 每图。下表另用固定阈值，直接解码同源视频，逐帧处理，仅对抽帧清单覆盖的位置计分。两种方式的输入编码、批量和阈值不同。

### 多帧评估

`--images` 指向独立测试图片目录，`--labels` 指向同名 TXT 目录。视频模式需要文件名符合 `视频前缀_描述_f零基帧号.jpg`。每段传一个 `--video 前缀=路径`，覆盖完整测试集合。请把示例的前缀和视频替换成实际来源。视频必须是抽取这些测试图的校正后视频。程序检查帧内容与图片是否接近。每次使用新的输出文件。

~~~powershell
python -m experiments.detection_evaluation --images datasets/speed_bump/images/test --labels datasets/speed_bump/labels/test --video v001=road.mp4 --video v002=bridge.mp4 --video v003=park.mp4 --temporal --estimate-range --output outputs/history.json
~~~

去掉 `--temporal` 得到单帧基线，增加 `--lookahead 2` 评估双向关联。只评静态图时去掉所有视频和时序参数。JSON 记录逐图预测、真值、匹配和耗时。按置信度排序，IoU ≥ 0.5 一对一匹配。只用单帧权重阈值 0.25 和弱候选阈值 0.10。3 段视频共 2468 帧，均在视频边界重置历史。

| 模式 | TP / FP / FN | Precision | Recall | F1 | 双目标全部命中 | 负样本误报警帧 | 中位 / P95 检测耗时 |
|---|---|---:|---:|---:|---:|---:|---:|
| 单帧 | 79 / 57 / 81 | 58.09% | 49.38% | 53.38% | 14/64 | 8/32 | 16.94 / 23.44 ms |
| 历史关联 | 86 / 66 / 74 | 56.58% | 53.75% | 55.13% | 15/64 | 8/32 | 19.61 / 26.03 ms |
| 前视 2 帧 | 87 / 70 / 73 | 55.41% | 54.38% | 54.89% | 16/64 | 9/32 | 19.35 / 24.28 ms |

耗时仅对标注帧统计，已预热，包含检测器推理和关联，不含解码、稳像、等待、测距和显示。测量时 GPU 同时执行训练，不能据此承诺整机帧率。

### 距离、亮度与错误分析

`--estimate-range` 用自采相机的地面单应性和人工框底边中点估算前向距离，分组依据不使用预测框。网格稳像会引入坐标偏差，以下仅用于分析相对难度，不能作为实测距离或测距精度结论。

| 参考前向距离 | 单帧召回 | 历史关联召回 | 前视 2 帧召回 |
|---|---:|---:|---:|
| 小于 3 m | 36/39 | 36/39 | 36/39 |
| 3 至不足 6 m | 32/65 | 35/65 | 36/65 |
| 6 m 及以上 | 11/56 | 15/56 | 15/56 |

有实测记录时传入 `--metadata` CSV，列名为 `image,box_index,forward_m,lighting`。image 为带扩展名的图片名，box_index 从零开始，按非空标签行排序。实测距离和现场光照优先使用，缺失时分别标记为估算或未知、画面灰度代理。各组成功率按命中真值框数除以该组总框数计算。

测试图没有逐目标实测距离和光照记录，正样本均落在平均灰度 [85,170) 组。为检查亮度敏感性，对同一组 JPEG 在内存中按通道乘固定系数并截断到 255。静态图固定阈值下，`--gain 0.6` 命中 83/160，原图 79/160，`--gain 1.4` 命中 77/160。这只能反映像素增益变化，真实夜间、逆光和不同实测距离的成功率仍需现场数据。

抽查发现白色横向道路标线会触发误报，连续帧出现相同标线时历史关联也可能延续误报。远处并排带体常只检出一侧，薄框上下偏移也会使 IoU 降到阈值以下。历史关联多命中 7 个目标，同时增加 9 个未匹配框。前视模式再多命中 1 个目标，但增加 4 个未匹配框。保留单帧默认设置，实时侧重召回时可试历史关联。后续建议在训练来源中补充标线负样本和远距离双目标，使用验证集调整阈值，避免按测试集挑选参数。
