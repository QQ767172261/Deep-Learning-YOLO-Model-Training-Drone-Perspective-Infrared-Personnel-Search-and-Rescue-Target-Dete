深度学习YOLO模型训练无人机视角下红外人员搜救目标检测数据集 利用红外摄像头在复杂环境中寻找失踪人员 通过无人机进行高效搜索和救援工作 无人机自动巡检与报警 快速定位被困人员
@[toc]

### 无人机视角下红外人员搜救目标检测数据集信息表

#### 数据集概述

| 项目 | 内容 |
|------|------|
| **数据集名称** | 无人机视角下红外人员搜救目标检测数据集 |
| **总图像数量** | 8,768 张 |
| **应用场景** | 红外成像下的人员搜救、无人机搜索与救援、安防监控 |
| **目标类别** | 单类别：`person`（人员） |
| **标注格式** | `.txt`（YOLO 格式）、COCO 格式、VOC 格式 |
| **涵盖场景** | 多种天气条件和不同飞行高度拍摄的红外图像 |

---

### 数据集划分及标注统计

| 数据集类型 | 图像数量 | 占比 | 用途 |
|------------|-----------|------|------|
| 训练集     | 5,548 张  | 63.3% | 用于模型训练 |
| 验证集     | 2,320 张  | 26.5% | 用于评估模型性能，调参 |
| 测试集     | 900 张    | 10.2% | 用于最终模型评估，确保泛化能力 |
| **总计**   | **8,768 张** | **100%** | —— |

---

### 类别标签对照表

| 类别编号 | 英文名称 | 中文名称 | 描述 |
|----------|----------|----------|------|
| 0        | person   | 人员     | 红外图像中的人员目标 |

---

### 数据集特点总结

- ✅ **大规模数据集**：包含 8,768 张红外图像，适用于多种环境下的人员搜救任务。
- ✅ **多格式支持**：提供 YOLO、COCO 和 VOC 三种标注格式，兼容多种目标检测框架。
- ✅ **单类别标注**：专注于人员检测，便于快速部署和应用。
- ✅ **复杂环境覆盖**：涵盖多种天气条件（如晴天、雨天、雾天等）和不同的飞行高度，增强模型在实际应用中的鲁棒性。

---

### 典型应用方向

- **无人机搜救**：利用红外摄像头在复杂环境中寻找失踪人员。
- **安防监控**：实时监测关键区域内的人员活动，提升安全性。
- **灾害响应**：在自然灾害发生后，通过无人机进行高效搜索和救援工作。
- **科研与教学**：适合用于目标检测算法的研究与开发，特别是在红外图像处理方面。

---



![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/66a2746303df450a9f43ccd019cf00ce.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/8888b3c064fd4728abcc4a73d2e7191f.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/3e6672f16a854348b3e66f827bb3cb3a.png)
 **无人机视角下红外人员搜救目标检测数据集** 是一个高质量、大规模的单类别（`person`）

以下是完整的 **环境搭建 → 数据准备 → 模型训练 → 推理 → 评估 → 部署建议** 全流程技术指导。代码示例，仅供参考学习。

---

## ✅ 一、环境配置

### 1. 安装 CUDA 驱动（GPU 加速）

确保 NVIDIA 显卡驱动已安装：

```bash
nvidia-smi
```

输出应显示 GPU 信息。推荐使用 **CUDA 11.8 或 12.1**。

---

### 2. 安装 Anaconda

下载并安装 [Anaconda](https://www.anaconda.com/products/distribution)（Python 3.9+ 推荐）。

---

### 3. 创建 Python 虚拟环境

```bash
conda create -n rescue_yolo python=3.9
conda activate rescue_yolo
```

---

### 4. 安装必要依赖

```bash
# 安装 PyTorch（以 CUDA 11.8 为例）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 安装 YOLOv8 官方库
pip install ultralytics opencv-python numpy matplotlib tqdm scikit-learn pandas pillow

# 可选：TensorBoard 可视化
pip install tensorboard

# 如果需要处理 VOC 或 COCO 数据
pip install lxml  # 用于解析 XML (VOC)
pip install pycocotools  # 用于处理 COCO 格式
```

验证 GPU 是否可用：

```python
python -c "import torch; print(torch.cuda.is_available())"
# 应输出 True
```

---

## ✅ 二、数据集结构与 `data.yaml` 配置（使用 YOLO 格式）

### 数据目录结构

```
rescue_dataset/
├── images/
│   ├── train/      # 5548 张
│   ├── val/        # 2320 张
│   └── test/       # 900 张
├── labels/
│   ├── train/      # 对应的 .txt 文件 (YOLO 格式)
│   ├── val/
│   └── test/
└── data.yaml       # 数据配置文件
```

> ✅ 你已有 YOLO 格式标注，可直接使用。

---

### 创建 `data.yaml`

在项目根目录创建 `data.yaml` 文件：

```yaml
# data.yaml
train: ./rescue_dataset/images/train
val: ./rescue_dataset/images/val
test: ./rescue_dataset/images/test  # 支持独立测试集评估

# 类别数量（单类别）
nc: 1

# 类别名称
names:
  - person

# 中文名称（用于可视化）
names_zh:
  - 人员
```

---

## ✅ 三、调用 YOLOv8 官方预训练模型进行训练

数据集规模较大（共 8768 张），适合训练高性能模型。使用 **YOLOv8m 或 YOLOv8l** 提升小目标（远距离人员）检测能力。

```python
from ultralytics import YOLO

# 加载官方预训练模型（推荐使用 yolov8m.pt）
model = YOLO('yolov8m.pt')  # 自动下载 ImageNet 预训练权重

# 开始训练
results = model.train(
    data='data.yaml',           # 数据配置文件
    epochs=120,                 # 训练轮数（数据量大，无需过多 epoch）
    batch=32,                   # 根据显存调整（RTX 3090 可用 64）
    imgsz=640,                  # 输入尺寸（可尝试 800 提升小目标检测）
    optimizer='AdamW',          # 更稳定优化器
    lr0=0.001,                  # 初始学习率
    weight_decay=0.0005,
    momentum=0.937,

    # 数据增强（关键！提升泛化）
    augment=True,
    hsv_h=0.015,                # 色调扰动（红外图像可能不敏感）
    hsv_s=0.5,                  # 饱和度（红外图可用较低值）
    hsv_v=0.4,
    degrees=10.0,               # 随机旋转
    translate=0.1,
    scale=0.5,
    shear=0.0,
    flipud=0.0,
    fliplr=0.5,                 # 左右翻转
    mosaic=1.0,                 # Mosaic 增强（强烈推荐）
    mixup=0.1,                  # MixUp
    copy_paste=0.2,             # Copy-Paste Augmentation（对小人像极有效）

    # 正则化
    dropout=0.2,
    label_smoothing=0.05,       # 标签平滑，防止过拟合

    # 学习率调度
    cos_lr=True,                # 余弦退火学习率

    # 保存与日志
    project='runs/train',
    name='rescue_yolov8m',
    save=True,
    save_period=10,
    exist_ok=False,

    # 缓存（内存充足时开启）
    cache=False
)
```

> 💡 **建议**：
> - 使用 `copy_paste` 增强稀疏分布的“人员”目标。
> - 若目标较小（高空拍摄），尝试 `imgsz=800`。
> - 若显存不足，改用 `yolov8s.pt` 或降低 `batch=16`。

---

## ✅ 四、推理代码（单图 / 批量 / 视频）

### 1. 单张图像推理

```python
from ultralytics import YOLO
from PIL import Image

# 加载最佳模型
model = YOLO('runs/train/rescue_yolov8m/weights/best.pt')

# 推理
results = model('test_person.jpg', conf=0.3)  # 设置置信度阈值

# 显示结果
for r in results:
    im_array = r.plot()  # 绘制边界框和标签
    im = Image.fromarray(im_array[..., ::-1])  # BGR to RGB
    im.show()
```

---

### 2. 批量图像推理

```python
results = model.predict(
    source='rescue_dataset/images/test',
    save=True,
    project='runs/detect',
    name='rescue_test_results',
    conf=0.3,
    imgsz=640
)
print("批量推理完成")
```

---

### 3. 视频检测（如无人机巡检视频）

```python
results = model.predict(
    source='drone_rescue_video.mp4',
    save=True,
    project='runs/detect/video',
    name='rescue_video_result',
    show=False,
    conf=0.3
)
print("视频检测完成")
```

---

### 4. 实时摄像头检测（OpenCV）

```python
import cv2

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.3)
    annotated_frame = results[0].plot()

    cv2.imshow('Person Detection (Drone IR)', annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

---

## ✅ 五、模型评估（验证集 + 测试集）

### 1. 在验证集上评估

```python
metrics = model.val(
    data='data.yaml',
    split='val',
    batch=32,
    imgsz=640,
    save_json=False,
    project='runs/val',
    name='rescue_eval'
)

print(f"mAP@0.5: {metrics.box.map50:.4f}")
print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
print(f"Precision: {metrics.box.p:.4f}")
print(f"Recall: {metrics.box.r:.4f}")
```

---

### 2. 在测试集上独立评估（最终性能）

```python
# 使用 test split 进行最终性能评估
test_metrics = model.val(
    data='data.yaml',
    split='test',
    save_json=True,
    name='test_final'
)

print(f"Test mAP@0.5: {test_metrics.box.map50:.4f}")
print(f"Test Recall: {test_metrics.box.r:.4f}")
```

---

## ✅ 六、可视化与分析

### 1. 使用中文标签显示

```python
# 修改模型类名显示为中文
model.names = ['人员']

results = model('test.jpg')
results[0].plot()  # 显示中文标签
```

### 2. 查看训练曲线

```bash
tensorboard --logdir runs/train/rescue_yolov8m
```

---

## ✅ 七、模型导出（ONNX / TensorRT / TFLite）

```python
# 导出为 ONNX（通用部署）
model.export(format='onnx', dynamic=True, opset=13, imgsz=640)

# 导出为 TensorRT（NVIDIA GPU 加速）
model.export(format='engine', half=True, dynamic=True)

# 导出为 TFLite（移动端）
model.export(format='tflite', int8=True)

# 导出为 CoreML（iOS）
model.export(format='coreml')
```

---

---


