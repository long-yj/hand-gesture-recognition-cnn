# Hand Gesture Recognition with CNN

[中文](#中文说明) | [English](#english-description)

## 中文说明

### 🤚 项目简介

这是一个基于卷积神经网络(CNN)的手势识别系统，使用TensorFlow/Keras深度学习框架，在Leap Motion手势数据集上训练，能够识别10种不同的手势动作。项目包含完整的数据预处理、模型训练、评估和实时识别功能。

### ✨ 主要功能

#### 核心功能
- **数据预处理**: 自动加载和预处理Leap Motion手势图像数据集
- **模型训练**: 基于CNN的深度学习模型训练
- **模型评估**: 详细的性能评估（准确率、混淆矩阵、分类报告）
- **实时识别**: 通过摄像头实时识别手势动作
- **视频识别**: 支持视频文件中的手势识别

#### 识别手势类型
系统可以识别以下10种手势：
1. **palm** (手掌) - 张开的手掌
2. **l** (L形手势) - 大拇指和食指形成L形
3. **fist** (拳头) - 握紧的拳头
4. **fist_moved** (移动拳头) - 移动中的拳头
5. **thumb** (大拇指) - 竖起大拇指
6. **index** (食指) - 伸出食指
7. **ok** (OK手势) - 大拇指和食指形成圆圈
8. **palm_moved** (移动手掌) - 移动中的手掌
9. **c** (C形手势) - 手掌弯曲形成C形
10. **down** (向下) - 大拇指向下

### 🛠️ 技术栈

- **深度学习框架**: TensorFlow 2.x / Keras
- **图像处理**: OpenCV, PIL
- **数据处理**: NumPy, scikit-learn
- **可视化**: Matplotlib
- **进度显示**: tqdm
- **模型架构**: 2D CNN (卷积神经网络)

### 📁 项目结构

```
hand-gesture-recognition-cnn/
├── data/                              # 数据目录
│   ├── leap_gesture_dataset/         # Leap Motion手势数据集
│   │   └── leapGestRecog/           # 原始图像数据
│   │       ├── 00/                   # 用户0的手势
│   │       │   ├── 01_palm/         # 200张手掌图片
│   │       │   ├── 02_l/            # 200张L形手势图片
│   │       │   └── ...              # 其他手势
│   │       ├── 01/ ~ 09/            # 其他用户数据
│   │       └── leapGestRecog/       # 额外数据
│   └── processed_images/             # 预处理后的数据
│       ├── X_train.npy              # 训练集特征
│       ├── y_train.npy              # 训练集标签
│       ├── X_test.npy               # 测试集特征
│       ├── y_test.npy               # 测试集标签
│       └── label_map.npy            # 标签映射
├── MicrosoftGestureDataset-RC/       # Microsoft手势数据集（可选）
├── models/                           # 模型保存目录
├── src/                              # 源代码目录
├── prepare_image_data.py            # 数据预处理脚本
├── train_image_model.py             # 模型训练脚本
├── real_time_recognition.py         # 实时识别脚本
├── video_gesture_recognition.py     # 视频识别脚本
├── best_image_model.h5              # 训练好的模型文件
├── training_history.png             # 训练历史曲线
├── confusion_matrix.png             # 混淆矩阵图
├── requirements.txt                 # 依赖包列表
└── README.md                        # 项目说明文档
```

### 🚀 快速开始

#### 1. 安装依赖

```bash
pip install -r requirements.txt
```

或手动安装：
```bash
pip install tensorflow opencv-python numpy matplotlib scikit-learn tqdm h5py pillow
```

#### 2. 数据准备

确保数据集已解压到 `data/leap_gesture_dataset/leapGestRecog/` 目录下。

运行数据预处理脚本：
```bash
python prepare_image_data.py
```

这将：
- 加载所有手势图像（约20,000张）
- 调整图像大小为128x128
- 归一化像素值到[0,1]
- 划分训练集和测试集（80%/20%）
- 保存预处理后的数据为.npy文件

#### 3. 训练模型

```bash
python train_image_model.py
```

训练过程：
- 自动加载预处理的数据
- 构建CNN模型（3个卷积层 + 2个全连接层）
- 使用类别权重解决数据不平衡
- 应用早停和模型检查点
- 生成训练历史曲线和混淆矩阵

训练完成后将生成：
- `best_image_model.h5` - 最佳模型权重
- `training_history.png` - 训练准确率和损失曲线
- `confusion_matrix.png` - 混淆矩阵可视化

#### 4. 实时识别

使用摄像头进行实时手势识别：
```bash
python real_time_recognition.py
```

操作说明：
- 程序会自动打开摄像头
- 将手部放在摄像头前
- 屏幕上会实时显示识别结果和置信度
- 按 `q` 键退出

### 📊 模型架构

```python
Model: Sequential
_________________________________________________________________
Layer (type)                 Output Shape              Param #   
=================================================================
Conv2D-1                     (None, 126, 126, 32)      320       
BatchNormalization-1         (None, 126, 126, 32)      128       
MaxPooling2D-1               (None, 63, 63, 32)        0         
_________________________________________________________________
Conv2D-2                     (None, 61, 61, 64)        18,496    
BatchNormalization-2         (None, 61, 61, 64)        256       
MaxPooling2D-2               (None, 30, 30, 64)        0         
_________________________________________________________________
Conv2D-3                     (None, 28, 28, 128)       73,856    
BatchNormalization-3         (None, 28, 28, 128)       512       
MaxPooling2D-3               (None, 14, 14, 128)       0         
_________________________________________________________________
Flatten                      (None, 25088)             0         
Dense-1                      (None, 128)               3,211,392 
Dropout                      (None, 128)               0         
Dense-2 (Softmax)            (None, 10)                1,290     
=================================================================
Total params: 3,306,250
Trainable params: 3,305,802
Non-trainable params: 448
```

### 📈 训练技巧

#### 数据增强
- 图像归一化（0-1范围）
- 灰度图像处理
- 图像大小标准化（128x128）

#### 优化策略
- **优化器**: Adam
- **损失函数**: Categorical Crossentropy
- **批次大小**: 64
- **学习率**: 默认（Adam自适应）
- **类别权重**: 自动计算，解决数据不平衡
- **早停**: 验证损失5轮不降则停止
- **模型检查点**: 保存验证准确率最高的模型

#### 正则化
- **Dropout**: 0.5 (防止过拟合)
- **Batch Normalization**: 每个卷积层后使用
- **验证集**: 20%的训练数据用于验证

### 🎯 性能指标

基于测试集的典型性能：
- **准确率**: ~85-95%（取决于训练轮数和数据质量）
- **训练时间**: 约10-30分钟（取决于硬件）
- **推理速度**: 实时（>30 FPS）

### 🔍 核心代码说明

#### 数据加载
```python
def load_and_preprocess_images(data_dir, img_size=(128, 128)):
    # 扫描所有手势类别
    gesture_paths = glob.glob(os.path.join(data_dir, '??', '??_*'))
    
    # 处理每张图像
    for img_path in tqdm(all_image_paths):
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, img_size)
        img = img / 255.0  # 归一化
        images.append(img)
        labels.append(label)
```

#### 模型构建
```python
def build_model(input_shape, num_classes):
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        
        Conv2D(64, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),

        Conv2D(128, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),

        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    return model
```

#### 实时识别
```python
while True:
    ret, frame = cap.read()
    img_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    img_resized = cv2.resize(img_gray, (128, 128))
    img_normalized = img_resized / 255.0
    
    prediction = model.predict(img_normalized)
    predicted_class = np.argmax(prediction)
    confidence = np.max(prediction)
```

### 🎨 可视化结果

项目生成以下可视化图表：

1. **训练历史曲线** (`training_history.png`)
   - 训练/验证准确率随轮次变化
   - 训练/验证损失随轮次变化

2. **混淆矩阵** (`confusion_matrix.png`)
   - 显示各类别的预测情况
   - 识别容易混淆的手势对

### 🎯 应用场景

- 人机交互界面
- 虚拟现实(VR)控制
- 智能家居控制
- 手语翻译系统
- 体感游戏
- 无接触操作系统
- 深度学习教学案例

### ⚙️ 系统要求

- **操作系统**: Windows / Linux / macOS
- **Python版本**: 3.7+
- **内存**: 建议8GB以上
- **显卡**: 可选（CUDA支持的GPU可加速训练）
- **摄像头**: 实时识别需要

### 📝 注意事项

1. **数据集大小**: 约2-3GB，首次运行需要时间加载
2. **训练时间**: CPU训练较慢，建议使用GPU
3. **摄像头要求**: 实时识别需要清晰的摄像头
4. **中文显示**: 需要系统安装中文字体（微软雅黑）
5. **内存管理**: 批量加载图像需要足够内存

### 🔧 常见问题

**Q: 训练时内存不足怎么办？**
A: 减小批次大小（batch_size），或减少训练数据量。

**Q: 识别准确率不高怎么办？**
A: 1) 增加训练轮数 2) 调整学习率 3) 使用数据增强 4) 增加模型复杂度

**Q: 实时识别延迟高怎么办？**
A: 1) 使用GPU加速 2) 减小输入图像尺寸 3) 简化模型结构

**Q: 摄像头打不开怎么办？**
A: 检查摄像头索引号，尝试修改 `cv2.VideoCapture(0)` 中的数字。

### 🚀 未来扩展

- [ ] 支持更多手势类型
- [ ] 实现动态手势识别（手势轨迹）
- [ ] 迁移学习（使用预训练模型）
- [ ] 数据增强（旋转、缩放、亮度调整）
- [ ] 模型压缩和优化
- [ ] 移动端部署（TensorFlow Lite）
- [ ] Web端部署（TensorFlow.js）
- [ ] 多手同时识别

### 📚 数据集说明

#### Leap Motion Gesture Dataset
- **来源**: Kaggle
- **规模**: 约20,000张图像
- **用户数**: 10个不同用户
- **手势类别**: 10种
- **图像格式**: PNG灰度图
- **分辨率**: 变化（预处理统一为128x128）

### 🤝 贡献

欢迎提交Issue和Pull Request来改进这个项目！

可能的贡献方向：
- 改进模型架构
- 添加新的手势类型
- 优化识别速度
- 完善文档和教程

### 📄 许可证

本项目仅供学习和研究使用。数据集版权归原作者所有。

### 📖 参考资料

- TensorFlow官方文档: https://www.tensorflow.org/
- Keras文档: https://keras.io/
- OpenCV文档: https://docs.opencv.org/
- Leap Motion数据集: https://www.kaggle.com/

---

## English Description

### 🤚 Project Overview

A Convolutional Neural Network (CNN) based hand gesture recognition system using TensorFlow/Keras, trained on the Leap Motion gesture dataset. The system can recognize 10 different hand gestures and includes complete data preprocessing, model training, evaluation, and real-time recognition capabilities.

### ✨ Key Features

#### Core Functions
- **Data Preprocessing**: Automatic loading and preprocessing of Leap Motion gesture images
- **Model Training**: CNN-based deep learning model training
- **Model Evaluation**: Detailed performance metrics (accuracy, confusion matrix, classification report)
- **Real-time Recognition**: Live gesture recognition through webcam
- **Video Recognition**: Gesture recognition in video files

#### Recognized Gesture Types
The system can recognize 10 gestures:
1. **palm** - Open palm
2. **l** - L-shape (thumb and index finger)
3. **fist** - Closed fist
4. **fist_moved** - Moving fist
5. **thumb** - Thumbs up
6. **index** - Index finger pointing
7. **ok** - OK sign (thumb and index forming circle)
8. **palm_moved** - Moving palm
9. **c** - C-shape curve
10. **down** - Thumbs down

### 🛠️ Tech Stack

- **Deep Learning**: TensorFlow 2.x / Keras
- **Image Processing**: OpenCV, PIL
- **Data Processing**: NumPy, scikit-learn
- **Visualization**: Matplotlib
- **Progress Display**: tqdm
- **Model Architecture**: 2D CNN

### 🚀 Quick Start

#### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

Or manually:
```bash
pip install tensorflow opencv-python numpy matplotlib scikit-learn tqdm h5py pillow
```

#### 2. Prepare Data

Ensure the dataset is extracted to `data/leap_gesture_dataset/leapGestRecog/`.

Run preprocessing:
```bash
python prepare_image_data.py
```

This will:
- Load all gesture images (~20,000 images)
- Resize to 128x128
- Normalize pixel values to [0,1]
- Split into train/test sets (80%/20%)
- Save preprocessed data as .npy files

#### 3. Train Model

```bash
python train_image_model.py
```

Training process:
- Load preprocessed data
- Build CNN model (3 conv layers + 2 FC layers)
- Apply class weights for imbalanced data
- Use early stopping and checkpoints
- Generate training curves and confusion matrix

Outputs:
- `best_image_model.h5` - Best model weights
- `training_history.png` - Training accuracy/loss curves
- `confusion_matrix.png` - Confusion matrix visualization

#### 4. Real-time Recognition

Use webcam for real-time gesture recognition:
```bash
python real_time_recognition.py
```

Instructions:
- Program automatically opens webcam
- Place hand in front of camera
- Recognition results displayed in real-time
- Press `q` to exit

### 📊 Model Architecture

```
Total params: 3,306,250
Trainable params: 3,305,802
Non-trainable params: 448
```

3 convolutional layers with batch normalization
2 fully connected layers with dropout
Softmax output for 10 classes

### 📈 Training Techniques

#### Optimization
- **Optimizer**: Adam
- **Loss**: Categorical Crossentropy
- **Batch Size**: 64
- **Class Weights**: Auto-calculated for imbalanced data
- **Early Stopping**: Patience of 5 epochs
- **Model Checkpoint**: Save best validation accuracy

#### Regularization
- **Dropout**: 0.5
- **Batch Normalization**: After each conv layer
- **Validation Split**: 20% of training data

### 🎯 Performance

Typical performance on test set:
- **Accuracy**: ~85-95%
- **Training Time**: 10-30 minutes (hardware dependent)
- **Inference Speed**: Real-time (>30 FPS)

### 🎯 Use Cases

- Human-computer interaction
- Virtual Reality (VR) controls
- Smart home control
- Sign language translation
- Gesture-based gaming
- Touchless operation systems
- Deep learning teaching examples

### ⚙️ System Requirements

- **OS**: Windows / Linux / macOS
- **Python**: 3.7+
- **RAM**: 8GB+ recommended
- **GPU**: Optional (CUDA-supported GPU accelerates training)
- **Webcam**: Required for real-time recognition

### 📝 Notes

1. **Dataset Size**: ~2-3GB, initial loading takes time
2. **Training Time**: CPU training is slow, GPU recommended
3. **Webcam**: Clear webcam required for real-time recognition
4. **Memory**: Sufficient RAM needed for batch image loading

### 🚀 Future Extensions

- [ ] Support more gesture types
- [ ] Dynamic gesture recognition (gesture trajectory)
- [ ] Transfer learning (use pretrained models)
- [ ] Data augmentation
- [ ] Model compression and optimization
- [ ] Mobile deployment (TensorFlow Lite)
- [ ] Web deployment (TensorFlow.js)
- [ ] Multi-hand recognition

### 📚 Dataset

#### Leap Motion Gesture Dataset
- **Source**: Kaggle
- **Size**: ~20,000 images
- **Users**: 10 different users
- **Gestures**: 10 types
- **Format**: PNG grayscale
- **Resolution**: Variable (preprocessed to 128x128)

### 🤝 Contributing

Issues and Pull Requests are welcome!

Possible contributions:
- Improve model architecture
- Add new gesture types
- Optimize recognition speed
- Enhance documentation

### 📄 License

This project is for educational and research purposes only. Dataset copyright belongs to original authors.

### 📖 References

- TensorFlow: https://www.tensorflow.org/
- Keras: https://keras.io/
- OpenCV: https://docs.opencv.org/
- Leap Motion Dataset: https://www.kaggle.com/
