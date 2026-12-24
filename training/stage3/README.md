# 第三阶段负样本微调

[三阶段实验结果](../../docs/stage3/README.md)包含逐图统计和每份权重的 SHA-256。仓库仅保存脚本和实验记录。运行需要本地数据与权重，不会修改检测器的默认配置。

## 目录与环境

从仓库根目录运行。实测为 Windows、Python 3.14、PyTorch 2.9.1+cu128、Ultralytics 8.4.236、RTX 4070 SUPER。按[检测说明](../../docs/detection.md)安装 GPU 版 PyTorch 和 requirements-detection.txt。使用普通 Python 模式，脚本通过断言阻止错误划分，不要使用 -O。

默认数据根目录是仓库的父目录。可用环境变量 CV_STAGE_ROOT 指定另一绝对路径。所需文件布局如下。

~~~text
<数据根目录>/
  v2d_stage1/
    manifest.csv
    images/{train,val}/   labels/{train,val}/
    runs/external/weights/best.pt
    runs/independent_relabel/{test_manifest.csv,summary.json}
  v2d_stage2/
    manifest.csv
    images/{train,val}/   labels/{train,val}/
    yolo26n.pt
    runs/finetune/weights/best.pt
    runs/independent_relabel/{test_manifest.csv,summary.json}
  rebuild/relabel/        原始复核图及同名 TXT
  v2d_stage3/             构建、训练和评估输出
~~~

### 复测已有权重

已有实验目录需包含 v2d_stage3 下的 manifest.csv、complete.json、runs/finetune/weights/best.pt。独立测试不依赖第三阶段训练清单中的绝对图像路径。重新评估验证集还需原位置的 dataset.yaml、train.txt、val.txt、images 和 labels。

~~~powershell
python training/stage3/evaluate.py
~~~

脚本检查三份权重、测试清单、图像及标注哈希，确认 128 张测试图和 3 个视频未混入第三阶段数据，使用临时目录隔离测试集。输出 test_summary.json、test_images.csv 和 runs 下的各阶段预测。再次运行将刷新本地汇总，仓库中的实验快照保持不变。

### 从头构建并微调

请在没有已有第三阶段输出的新数据根目录中执行。脚本使用前两阶段固定清单与权重，不能直接套用到其他数据集。每步成功后再执行下一步。

~~~powershell
python training/stage3/audit.py
python training/stage3/mine.py
python training/stage3/review.py
python training/stage3/patches.py
~~~

检查 review0.jpg 与 review.csv，参照[复核记录](../../docs/stage3/decisions.csv)确认斑马线和路面箭头。检查 pool/roads*.jpg 中的背景裁剪。build.py 固定了本次选中的来源帧，若数据或模型改变，需重新复核并更新选择。含目标的原图保留真值标签。

~~~powershell
python training/stage3/build.py
python training/stage3/verify.py
python training/stage3/train.py
python training/stage3/compare.py
~~~

训练清单引用前两阶段原图，images/train 仅含 125 张新裁剪。verify.py 检查实际清单、哈希、划分、近重复和 YOLO 格式。train.py 从第二阶段权重开始新一轮训练，拒绝覆盖已有训练目录。仅在训练中断且存在有效 last.pt 时使用 python training/stage3/train.py resume。compare.py 在 183 张验证图上对照第二、三阶段，写入 comparison.md。模型、评估阈值固定后再运行独立测试。
