import os
import cv2
import numpy as np
import re
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
import tqdm
import glob

def load_and_preprocess_images(data_dir, img_size=(128, 128)):
    """
    加载、预处理并标记来自Kaggle手势数据集的图像。
    使用 glob 精确匹配已知的 '.../00/01_palm' 目录结构。
    """
    images = []
    labels = []

    print("正在扫描所有手势类别...")
    # 模式: data_dir/00/01_palm, data_dir/00/02_l, ...
    gesture_paths = glob.glob(os.path.join(data_dir, '??', '??_*'))

    if not gesture_paths:
        # 使用更具体的错误消息
        raise FileNotFoundError(f"在 '{data_dir}' 目录中找不到符合 '??/??_*' 格式的子目录结构 (例如 '00/01_palm')。请检查数据集的路径和结构。")

    # 从找到的路径中构建标签映射
    all_gesture_names = set()
    for path in gesture_paths:
        gesture_folder_name = os.path.basename(path)
        gesture_name = gesture_folder_name.split('_', 1)[1]
        all_gesture_names.add(gesture_name)

    sorted_gestures = sorted(list(all_gesture_names))
    label_map = {name: i for i, name in enumerate(sorted_gestures)}
    print(f"发现 {len(label_map)} 个手势类别: {list(label_map.keys())}")

    # 加载所有图像路径
    print("正在加载图像...")
    all_image_paths = []
    # 遍历我们之前找到的每个手势文件夹
    for gesture_path in gesture_paths:
        image_files = glob.glob(os.path.join(gesture_path, '*.png'))
        all_image_paths.extend(image_files)

    for img_path in tqdm.tqdm(all_image_paths, desc="处理图像"):
        # 从图像路径中提取手势名称
        # img_path 的结构是: .../00/01_palm/some_image.png
        # 我们需要 '01_palm' 这部分
        gesture_folder_name = os.path.basename(os.path.dirname(img_path))
        gesture_name_key = gesture_folder_name.split('_', 1)[1]
        
        if gesture_name_key in label_map:
            label = label_map[gesture_name_key]

            # 修正中文路径读取问题
            img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            
            if img is not None:
                img = cv2.resize(img, img_size)
                img = img / 255.0
                images.append(img)
                labels.append(label)

    images = np.array(images, dtype='float32')
    labels = np.array(labels, dtype='int32')

    images = np.expand_dims(images, axis=-1)
    labels = to_categorical(labels, num_classes=len(label_map))

    print(f"\n加载了 {len(images)} 张图像。")
    return images, labels, label_map

def main():
    # 修正：脚本位于项目根目录，因此其所在目录就是项目根目录
    project_root = os.path.dirname(os.path.abspath(__file__))
    
    # 从顶层开始搜索，忽略内部结构
    base_data_dir = os.path.join(project_root, 'data', 'leap_gesture_dataset', 'leapGestRecog')
    save_dir = os.path.join(project_root, 'data', 'processed_images')
    
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    images, labels, label_map = load_and_preprocess_images(base_data_dir)

    X_train, X_test, y_train, y_test = train_test_split(
        images, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    print(f"训练集大小: {X_train.shape[0]}")
    print(f"测试集大小: {X_test.shape[0]}")

    np.save(os.path.join(save_dir, 'X_train.npy'), X_train)
    np.save(os.path.join(save_dir, 'y_train.npy'), y_train)
    np.save(os.path.join(save_dir, 'X_test.npy'), X_test)
    np.save(os.path.join(save_dir, 'y_test.npy'), y_test)
    np.save(os.path.join(save_dir, 'label_map.npy'), label_map)
    
    print(f"\n处理完成的数据已保存至 '{save_dir}' 目录。")
    print("现在可以运行新的训练脚本来训练2D-CNN模型了。")

if __name__ == '__main__':
    try:
        import cv2
        import tqdm
    except ImportError:
        print("正在安装 opencv-python 和 tqdm...")
        import subprocess
        import sys
        subprocess.check_call([sys.executable, "-m", "pip", "install", "opencv-python", "tqdm"])
        print("安装完成，请重新运行此脚本。")
        sys.exit(0)
        
    main() 