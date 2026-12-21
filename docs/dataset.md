# 减速带数据集构建

本项目分别构建外部数据集和自采数据集。外部数据用于训练和验证，自采数据保留独立测试集。两套清单独立生成。仓库只提供构建脚本、配置示例和测试。原图、标注、视频和模型需另行准备。下文的目录名和视频前缀仅作示例，统计表记录实际构建结果。

## 统一格式

最终标签采用单类 YOLO 检测格式，每行依次为 `0 x_center y_center width height`，对应类别 `speed_bump`。坐标以当前图片的宽高归一化。图像和标签同名，无目标图片保留空 TXT，缺少 TXT 视为错误。每条带体按可见边缘紧贴标注，底边尽量贴近接地点，排除阴影。横向有明确物理间隔的带体分别标注，连续带体上的黄黑色块不拆分。远处小框、遮挡、画面截断和并排目标应放大复核。仅有行人、车道线、斑马线等干扰物的道路图可以作为负样本。

在仓库根目录运行。建议 Python 3.12、OpenCV 4.13 和 NumPy 2.x。构建脚本不依赖 PyTorch。新一轮构建请指定新输出目录。两套构建结果均含 `images/<split>`、`labels/<split>`、`manifest.csv` 和可随目录移动的 `dataset.yaml`。训练或评估时优先指定实际输出目录内的 YAML。

~~~powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests
~~~

## 自采数据

`data/relabel` 代表人工复核后的扁平 JPG/TXT 目录，可直接传外部路径。文件名保留来源视频编号和零基帧号，例如 `v001_road_f0000148.jpg` 表示视频 `v001` 中帧号为 148 的图片。若已有人工复核结果，可直接校验和划分。示例用 `v002` 验证、`v003` 测试，其余视频训练。请根据拍摄地点和文件名替换示例前缀。

~~~powershell
python scripts/check_labels.py data/relabel
python scripts/split_dataset.py --source data/relabel --val v002 --test v003 -o datasets/speed_bump
~~~

校验覆盖图像解码、文件配对、类别、坐标范围、非有限值、退化框和重复框。划分按视频前缀分组，拒绝跨集合字节相同的图片。文件哈希无法识别所有近重复画面。若一段视频的末尾和下一段的开头拍到同一路段，应将两段归入同一集合。按地点和带体实例检查后，用 `--val` 和 `--test` 分别指定验证和测试视频前缀，多个前缀用空格分隔。

| 集合 | 来源视频 | 图片 | 占比 | 空标签 | 框 |
|---|---|---:|---:|---:|---:|
| train | 14 段 | 832 | 72.8% | 26 | 1096 |
| val | 4 段 | 183 | 16.0% | 77 | 152 |
| test | 3 段 | 128 | 11.2% | 32 | 160 |
| 总计 | 21 段有入选帧 | 1143 | 100% | 135 | 1408 |

以上为复标结果的结构检查统计，不能替代逐图语义复核。测试集只用于最终评价。仓库的 [配置示例](../training/dataset.yaml) 对应上述默认输出。

### 原片预处理

23 段 1920×1080、30 fps 原片共 20727 帧。支架移动采集包含接近、通过减速带及无目标道路等画面。使用 [相机配置](../configs/camera.yaml) 的 K、D 和 α=0.5 的 P，按传感器网格估计原始帧间运动，双向平滑后合并去畸变映射，仅重采样一次。保留全画幅，越界填黑。H.264 先解复用为临时码流以保留尾帧。逐段核对输出分辨率、帧率、帧数和解码结果。此处为离线数据制备，实时测距应使用与地面标定对应的去畸变坐标。

#### 已有裁剪画布上的标注

仅当源图像采用相同相机内参和畸变系数、α=0 去畸变、居中保留 80% 视野及相同的离线网格稳像算法时，才可使用此迁移方法。准备原始视频、人工审查过的 JPG/TXT 和抽帧时生成的 `frames.csv`。清单中的 `image`、`video`、`frame` 分别记录图片文件名、来源视频路径和零基帧号。

~~~powershell
python scripts/preprocess_images.py data/raw data/migration --csv data/candidates/selected/frames.csv --labels data/prelabel/images
~~~

脚本重建每帧在裁剪画布和全画幅上的动态网格，沿框的四边各采样 33 点，经原始传感器坐标反解至全画幅图像并取外接框。输出 `videos/`、`local/` 和逐视频 `logs/`。迁移前后均保留空标签。人工复核时特别检查扩大视野后新增的近场目标、源画面边缘截断、并排框和误检，将复核后的图片与标签单独保存至 `data/relabel/`。源画面外的目标需要人工补标。

#### 从未标注视频开始

扫描需要 YOLOv4 配置及权重，预标注另需 Windows Darknet，具体文件见 [README](../README.md)。已有人工标注时可以跳过模型辅助步骤。

~~~powershell
python scripts/preprocess_images.py data/raw data/processed
python scripts/extract_frames.py scan data/processed/videos
python scripts/extract_frames.py extract
python scripts/prelabel.py data/candidates/selected/images -o data/prelabel
~~~

按每秒 2 帧扫描，在分数达到 0.5 的采样点前 0.5 秒至后 0.25 秒筛选，每秒 6 个窗口优先取路面清晰帧，跳过 SSIM 达到 0.96 的相似帧。另需检查未触发的远处目标并补充负样本。预标注将 YOLOv4 的减速带类别 1 转成 0，人工复核后再划分。

## 外部数据

输入 `data/img` 为原始两类 JPG/TXT，类别 0 是行人，1 是减速带。外部图像不套用自采相机标定。文件名采用 `序列名_帧号.jpg`，水平翻转副本追加 `_flip`。以下示例将 `road_1.jpg`、`road_2.jpg` 等同一序列的原图留作验证。将 `--holdout road` 中的 `road` 换成实际验证序列名。清洗和裁剪都读取原始两类目录。

~~~powershell
python scripts/clean_external.py data/img data/clean
python scripts/check_labels.py data/clean/external
python scripts/generate_crops.py data/img data/crops
python scripts/build_external_dataset.py data/clean/external data/crops datasets/external --holdout road
~~~

1. 清洗时检查解码、框边界、重复框、像素哈希、亮度及清晰度。按文件名归并翻转版本，用反向缩略图平均绝对差小于 5 核实翻转。差异过大的同名变体标为 `check_flip`，单独复核。6000 张中排除 1982 张配对翻转图及 367 张纯数字命名的仅行人辅助图，保留 3651 张、5776 个减速带框。保留 7 张仅有翻转版的图及 216 张道路负样本。逐图决定见 `data/clean/external.csv`。
2. 按来源序列对帧号排序，取各序列前 85% 的帧组生成候选裁剪图，使用固定随机种子 42。生成 2774 张 16:9 视野裁剪和 4258 张双目标裁剪，裁剪标签沿用输入的两类编号。以实际裁剪像素边界重算框，部分可见的减速带若保留宽度不足 88% 或高度不足 75% 则放弃该裁剪。
3. 最终划分将 `--holdout` 指定的整段序列留作验证，排除该序列的所有增强版本。仅从已保留来源帧中选取非翻转裁剪。优先选 1200 张恰有两个减速带框且水平间隔至少为图宽 1% 的裁剪，再从其他来源帧选 800 张含目标的视野裁剪。每个原始帧最多追加一个裁剪，最终只保留减速带并统一为类别 0。可通过 `--holdout`、`--seed`、`--pair` 和 `--fov` 调整。
4. 训练原图覆盖晴天、夜间、阴天等场景。下表按最终图片计数，含增强样本。验证集只包含有目标画面，不用于单独估计无目标道路的误报率。外部数据不另划测试集，跨域效果使用独立自采测试集评估。

| 集合 | 原图 | 追加裁剪 | 总图片 | 占比 | 空标签 | 框 |
|---|---:|---:|---:|---:|---:|---:|
| train | 3361 | 2000 | 5361 | 94.9% | 216 | 8838 |
| val | 290 | 0 | 290 | 5.1% | 0 | 512 |

使用自采配置进行独立测试。外部配置只含 `train` 和 `val`，不包含独立测试集。
